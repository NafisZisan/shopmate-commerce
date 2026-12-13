"""AI Router for ShopMate Commerce (v1).

Handles:
- POST /v1/ai/{surface}/chat: Multi-surface chat gateway
- POST /v1/ai/{surface}/actions/confirm: Strongly typed, authorized action execution
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field
import redis.asyncio as aioredis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.chattermate_client import ChatterMateClient
from app.ai.gateway import (
    ChatIn,
    ChatOut,
    Surface,
    handle_chat,
)
from app.api.deps import (
    get_current_user_optional,
    get_current_user_required,
    get_db,
    get_redis,
)
from app.services.orders import (
    InvalidStateTransitionError,
    OrderNotFoundError,
    OrderService,
    OrderStatus,
)

router = APIRouter(prefix="/v1/ai", tags=["AI"])


# ---------------------------------------------------------------------------
# Dependencies & Helpers
# ---------------------------------------------------------------------------

def get_chattermate_client() -> ChatterMateClient:
    return ChatterMateClient()


def resolve_client_key(
    request: Request,
    cart_token: str | None = Header(default=None, alias="X-Cart-Token"),
) -> str:
    if cart_token:
        return cart_token
    cookie_token = request.cookies.get("cart_token")
    if cookie_token:
        return cookie_token
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown_client"


# ---------------------------------------------------------------------------
# Action Confirmation Payloads (Discriminated Unions)
# ---------------------------------------------------------------------------

class CancelOrderPayload(BaseModel):
    model_config = ConfigDict(frozen=True)
    order_id: UUID
    reason: str = Field(default="Cancelled via AI Assistant", max_length=500)


class ReturnItemInput(BaseModel):
    model_config = ConfigDict(frozen=True)
    order_item_id: UUID
    quantity: int = Field(gt=0)
    reason: str = Field(..., max_length=255)


class InitiateReturnPayload(BaseModel):
    model_config = ConfigDict(frozen=True)
    order_id: UUID
    items: list[ReturnItemInput] = Field(min_length=1)


class EscalateTicketPayload(BaseModel):
    model_config = ConfigDict(frozen=True)
    subject: str = Field(min_length=3, max_length=200)
    conversation_summary: str = Field(max_length=2000)
    transcript: list[dict[str, str]] = Field(default_factory=list)


class FlagLowStockPayload(BaseModel):
    model_config = ConfigDict(frozen=True)
    variant_id: UUID
    notes: str = Field(default="Flagged by admin copilot", max_length=500)


class ConfirmActionIn(BaseModel):
    model_config = ConfigDict(frozen=True)
    action: Literal[
        "request_cancellation",
        "initiate_return",
        "escalate_to_human",
        "flag_low_stock",
    ]
    payload: dict[str, Any]


class ActionExecutionResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    success: bool
    action: str
    resource_id: str | None = None
    message: str
    data: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Chat Endpoint
# ---------------------------------------------------------------------------

@router.post("/{surface}/chat", response_model=ChatOut)
async def chat_endpoint(
    surface: Surface,
    payload: ChatIn,
    request: Request,
    db: AsyncSession = Depends(get_db),
    redis_client: aioredis.Redis = Depends(get_redis),
    client: ChatterMateClient = Depends(get_chattermate_client),
    optional_user: Any | None = Depends(get_current_user_optional),
) -> ChatOut:
    user = None
    if surface == Surface.STOREFRONT:
        user = optional_user
    elif surface == Surface.CUSTOMER:
        if not optional_user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Customer portal AI requires authentication.",
            )
        user = optional_user
    elif surface == Surface.ADMIN:
        if not optional_user or not getattr(optional_user, "is_staff", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin portal AI requires staff authorization.",
            )
        user = optional_user

    client_key = payload.client_key or resolve_client_key(request)
    effective_req = ChatIn(
        message=payload.message,
        history=payload.history,
        conversation_id=payload.conversation_id,
        client_key=client_key,
    )

    return await handle_chat(
        surface=surface,
        user=user,
        req=effective_req,
        db=db,
        redis_client=redis_client,
        client=client,
    )


# ---------------------------------------------------------------------------
# Action Confirmation & Execution Endpoint
# ---------------------------------------------------------------------------

@router.post("/{surface}/actions/confirm", response_model=ActionExecutionResult)
async def confirm_action_endpoint(
    surface: Surface,
    body: ConfirmActionIn,
    db: AsyncSession = Depends(get_db),
    current_user: Any = Depends(get_current_user_required),
) -> ActionExecutionResult:
    """Validates and executes an AI-proposed action with full domain authorization."""

    # =========================================================================
    # Action 1: Order Cancellation
    # =========================================================================
    if body.action == "request_cancellation":
        if surface not in (Surface.CUSTOMER, Surface.ADMIN):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Action not permitted on this surface.",
            )

        try:
            req_data = CancelOrderPayload.model_validate(body.payload)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid payload for request_cancellation: {exc}",
            )

        order_svc = OrderService(db)

        # Ownership validation
        order_stmt = text(
            "SELECT customer_id, status FROM orders WHERE id = :order_id"
        )
        res = await db.execute(order_stmt, {"order_id": req_data.order_id})
        order_row = res.first()
        if not order_row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Order {req_data.order_id} not found.",
            )

        is_admin = getattr(current_user, "is_staff", False)
        if not is_admin and order_row.customer_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to cancel this order.",
            )

        try:
            updated_order = await order_svc.transition_order(
                order_id=req_data.order_id,
                to_status=OrderStatus.CANCELLED,
                actor_id=current_user.id,
                reason=req_data.reason,
            )
        except InvalidStateTransitionError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            )

        return ActionExecutionResult(
            success=True,
            action=body.action,
            resource_id=str(updated_order.id),
            message=f"Order #{updated_order.order_number} was successfully cancelled.",
            data={"status": updated_order.status.value},
        )

    # =========================================================================
    # Action 2: Initiate Return
    # =========================================================================
    if body.action == "initiate_return":
        if surface != Surface.CUSTOMER:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Returns can only be initiated from the customer portal.",
            )

        try:
            ret_data = InitiateReturnPayload.model_validate(body.payload)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid payload for initiate_return: {exc}",
            )

        # 1. Verify order ownership and delivery status
        chk_stmt = text(
            """
            SELECT id, customer_id, status, updated_at
            FROM orders
            WHERE id = :order_id
            """
        )
        ord_res = await db.execute(chk_stmt, {"order_id": ret_data.order_id})
        order = ord_res.first()
        if not order:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Order not found.",
            )

        if order.customer_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied to this order.",
            )

        if order.status not in (OrderStatus.DELIVERED.value, OrderStatus.COMPLETED.value):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Returns are only eligible for delivered orders (current status: {order.status}).",
            )

        # 2. Check for final sale items
        item_ids = [item.order_item_id for item in ret_data.items]
        item_stmt = text(
            """
            SELECT oi.id, oi.title, COALESCE((p.specs->>'final_sale')::boolean, false) AS is_final_sale
            FROM order_items oi
            LEFT JOIN products p ON p.id = oi.product_id
            WHERE oi.id = ANY(:item_ids) AND oi.order_id = :order_id
            """
        )
        items_res = await db.execute(
            item_stmt, {"item_ids": item_ids, "order_id": ret_data.order_id}
        )
        found_items = items_res.fetchall()

        if len(found_items) != len(item_ids):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="One or more specified order items are invalid for this order.",
            )

        for itm in found_items:
            if itm.is_final_sale:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Item '{itm.title}' is marked final sale and cannot be returned.",
                )

        # 3. Create return record & outbox event
        return_id = uuid4()
        now = datetime.now(timezone.utc)

        insert_ret = text(
            """
            INSERT INTO returns (id, order_id, customer_id, status, created_at, updated_at)
            VALUES (:id, :order_id, :customer_id, 'requested', :now, :now)
            """
        )
        await db.execute(
            insert_ret,
            {
                "id": return_id,
                "order_id": ret_data.order_id,
                "customer_id": current_user.id,
                "now": now,
            },
        )

        for itm in ret_data.items:
            insert_ret_item = text(
                """
                INSERT INTO return_items (id, return_id, order_item_id, quantity, reason, status)
                VALUES (:id, :return_id, :order_item_id, :qty, :reason, 'pending')
                """
            )
            await db.execute(
                insert_ret_item,
                {
                    "id": uuid4(),
                    "return_id": return_id,
                    "order_item_id": itm.order_item_id,
                    "qty": itm.quantity,
                    "reason": itm.reason,
                },
            )

        # Outbox event
        outbox_stmt = text(
            """
            INSERT INTO outbox_events (id, event_type, payload, status, created_at)
            VALUES (:id, 'return.requested', :payload, 'pending', :now)
            """
        )
        await db.execute(
            outbox_stmt,
            {
                "id": uuid4(),
                "payload": json.dumps(
                    {
                        "return_id": str(return_id),
                        "order_id": str(ret_data.order_id),
                        "customer_id": str(current_user.id),
                    }
                ),
                "now": now,
            },
        )
        await db.commit()

        return ActionExecutionResult(
            success=True,
            action=body.action,
            resource_id=str(return_id),
            message="Return request initiated successfully. A prepaid label instructions email has been sent.",
            data={"return_id": str(return_id), "status": "requested"},
        )

    # =========================================================================
    # Action 3: Escalate to Human Support Ticket
    # =========================================================================
    if body.action == "escalate_to_human":
        try:
            esc_data = EscalateTicketPayload.model_validate(body.payload)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid payload for escalate_to_human: {exc}",
            )

        ticket_id = uuid4()
        now = datetime.now(timezone.utc)
        user_id = getattr(current_user, "id", None)

        ticket_stmt = text(
            """
            INSERT INTO support_tickets (
                id, customer_id, subject, priority, status,
                transcript_snapshot, created_at, updated_at
            ) VALUES (
                :id, :customer_id, :subject, 'medium', 'open',
                :transcript, :now, :now
            )
            """
        )
        await db.execute(
            ticket_stmt,
            {
                "id": ticket_id,
                "customer_id": user_id,
                "subject": esc_data.subject,
                "transcript": json.dumps(
                    {
                        "summary": esc_data.conversation_summary,
                        "messages": esc_data.transcript,
                    }
                ),
                "now": now,
            },
        )

        outbox_stmt = text(
            """
            INSERT INTO outbox_events (id, event_type, payload, status, created_at)
            VALUES (:id, 'support.ticket_created', :payload, 'pending', :now)
            """
        )
        await db.execute(
            outbox_stmt,
            {
                "id": uuid4(),
                "payload": json.dumps(
                    {
                        "ticket_id": str(ticket_id),
                        "customer_id": str(user_id) if user_id else None,
                        "subject": esc_data.subject,
                    }
                ),
                "now": now,
            },
        )
        await db.commit()

        return ActionExecutionResult(
            success=True,
            action=body.action,
            resource_id=str(ticket_id),
            message="You have been placed in the support queue. An agent will respond via email shortly.",
            data={"ticket_id": str(ticket_id), "status": "open"},
        )

    # =========================================================================
    # Action 4: Flag Low Stock (Admin Operations)
    # =========================================================================
    if body.action == "flag_low_stock":
        if surface != Surface.ADMIN or not getattr(current_user, "is_staff", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin staff permissions required for this action.",
            )

        try:
            stock_data = FlagLowStockPayload.model_validate(body.payload)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid payload for flag_low_stock: {exc}",
            )

        audit_stmt = text(
            """
            INSERT INTO audit_logs (id, actor_id, event_type, target_id, details, created_at)
            VALUES (:id, :actor_id, 'inventory.flagged_low_stock', :target_id, :details, NOW())
            """
        )
        await db.execute(
            audit_stmt,
            {
                "id": uuid4(),
                "actor_id": current_user.id,
                "target_id": stock_data.variant_id,
                "details": json.dumps({"notes": stock_data.notes}),
            },
        )
        await db.commit()

        return ActionExecutionResult(
            success=True,
            action=body.action,
            resource_id=str(stock_data.variant_id),
            message=f"Variant {stock_data.variant_id} successfully flagged for restocking review.",
            data={"variant_id": str(stock_data.variant_id)},
        )

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Unsupported action: '{body.action}'",
    )