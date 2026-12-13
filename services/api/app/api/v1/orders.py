from typing import List, Optional
from uuid import UUID
from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel, Field
import redis.asyncio as aioredis

from app.api.deps import DbSession, get_current_user_optional, get_current_user_required, get_redis
from app.db.models import RoleEnum, User
from app.services.cart import CartService
from app.services.orders import (
    CustomerOrderSummary,
    IdempotencyInFlightError,
    InsufficientInventoryError,
    InvalidStateTransitionError,
    OrderDetail,
    OrderService,
    OrderStatus,
)

router = APIRouter(prefix="/v1/orders", tags=["Orders"])


class CheckoutRequest(BaseModel):
    idempotency_key: str = Field(..., min_length=16, max_length=128)
    shipping_address: dict
    billing_address: dict
    payment_method: str = "simulated_card"
    guest_email: Optional[str] = None


class TransitionOrderRequest(BaseModel):
    to_status: OrderStatus
    reason: Optional[str] = None


@router.post("/checkout", response_model=OrderDetail, status_code=status.HTTP_201_CREATED)
async def checkout(
    payload: CheckoutRequest,
    db: DbSession,
    redis: aioredis.Redis = Depends(get_redis),
    current_user: Optional[User] = Depends(get_current_user_optional),
    cart_token: Optional[str] = Header(default=None, alias="X-Cart-Token"),
):
    """Atomic checkout: locks stock, creates order & simulated payment, dispatches outbox event."""
    cart_id = f"user_{current_user.id}" if current_user else (cart_token or "guest_default")
    cart_svc = CartService(redis, db)
    cart = await cart_svc.get_cart(cart_id)

    if not cart.items:
        raise HTTPException(status_code=400, detail="Cannot checkout with an empty cart.")

    cart_items_data = [
        {
            "variant_id": str(i.variant_id),
            "quantity": i.quantity,
            "unit_price_cents": i.price_cents,
        }
        for i in cart.items
    ]

    order_svc = OrderService(db)
    customer_id = current_user.id if current_user else None
    email = current_user.email if current_user else payload.guest_email

    if not email:
        raise HTTPException(status_code=400, detail="Customer email is required for checkout.")

    try:
        order = await order_svc.create_order_checkout(
            idempotency_key=payload.idempotency_key,
            customer_id=customer_id,
            email=email,
            shipping_address=payload.shipping_address,
            billing_address=payload.billing_address,
            cart_items=cart_items_data,
        )
        # Clear cart on successful order commit
        await cart_svc.clear_cart(cart_id)
        return order
    except InsufficientInventoryError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except IdempotencyInFlightError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc))


@router.get("", response_model=List[CustomerOrderSummary])
async def list_customer_orders(
    db: DbSession,
    current_user: User = Depends(get_current_user_required),
):
    """Retrieves orders belonging strictly to the authenticated customer."""
    order_svc = OrderService(db)
    return await order_svc.get_customer_orders(current_user.id)


@router.get("/{order_id}", response_model=OrderDetail)
async def get_order_detail(
    order_id: UUID,
    db: DbSession,
    current_user: User = Depends(get_current_user_required),
):
    """Fetches full order details if owned by customer or if staff member."""
    order_svc = OrderService(db)
    order = await order_svc.get_order_by_id(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found.")

    is_staff = current_user.role in {RoleEnum.STAFF.value, RoleEnum.ADMIN.value, RoleEnum.SUPERADMIN.value}
    if order.customer_id != current_user.id and not is_staff:
        raise HTTPException(status_code=403, detail="Access denied.")

    return order


@router.post("/{order_id}/transition", response_model=OrderDetail)
async def transition_order(
    order_id: UUID,
    payload: TransitionOrderRequest,
    db: DbSession,
    current_user: User = Depends(get_current_user_required),
):
    """Enforces state transition rules, checks optimistic locks, and logs audit events."""
    order_svc = OrderService(db)
    order = await order_svc.get_order_by_id(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found.")

    is_staff = current_user.role in {RoleEnum.STAFF.value, RoleEnum.ADMIN.value, RoleEnum.SUPERADMIN.value}
    if not is_staff:
        # Customers can only transition to CANCELLED while pending or confirmed
        if payload.to_status != OrderStatus.CANCELLED or order.customer_id != current_user.id:
            raise HTTPException(status_code=403, detail="Unauthorized state transition.")

    try:
        return await order_svc.transition_order(
            order_id=order_id,
            to_status=payload.to_status,
            actor_id=current_user.id,
            reason=payload.reason,
        )
    except InvalidStateTransitionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
