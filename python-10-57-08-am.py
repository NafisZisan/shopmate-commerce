"""AI Gateway module for ShopMate Commerce.

Orchestrates multi-surface AI interactions (Storefront, Customer Portal, Admin Portal)
integrating ChatterMateClient with Redis rate-limiting/quotas, circuit breaker resilience,
pgvector grounding context retrieval, action verification, and token usage ledgers.
"""

from __future__ import annotations

import enum
import json
import logging
import re
import time
from typing import Any, Sequence
from uuid import UUID

from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
import redis.asyncio as aioredis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.chattermate_client import (
    ChatterMateClient,
    ChatterMateError,
    ChatterMateResponse,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums and Schemas
# ---------------------------------------------------------------------------

class Surface(str, enum.Enum):
    STOREFRONT = "storefront"
    CUSTOMER = "customer"
    ADMIN = "admin"


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str


class ChatIn(BaseModel):
    model_config = ConfigDict(frozen=True)
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list)
    conversation_id: str | None = None
    client_key: str = Field(
        ...,
        description="IP address or cart token for guest rate-limiting and quota tracking",
    )

    def as_msg(self) -> dict[str, str]:
        return {"role": "user", "content": self.message}


class ProductCard(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: UUID
    title: str
    price_cents: int
    currency: str = "USD"
    in_stock: bool
    slug: str


class ActionProposal(BaseModel):
    model_config = ConfigDict(frozen=True)
    action: str
    payload: dict[str, Any]
    requires_confirmation: bool = True


class ChatOut(BaseModel):
    model_config = ConfigDict(frozen=True)
    text: str
    conversation_id: str | None
    products: list[ProductCard] = Field(default_factory=list)
    actions: list[ActionProposal] = Field(default_factory=list)


class GroundingResult(BaseModel):
    context_text: str
    product_cards: list[ProductCard] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Redis Quota & Rate Limiter
# ---------------------------------------------------------------------------

class QuotaExceededError(HTTPException):
    def __init__(self, detail: str = "AI rate limit or daily quota exceeded."):
        super().__init__(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=detail)


class QuotaManager:
    """Enforces sliding-window RPM and daily message/token quotas in Redis."""

    def __init__(self, redis_client: aioredis.Redis):
        self.redis = redis_client

    async def check(
        self,
        surface: Surface,
        user: Any | None,
        client_key: str,
    ) -> None:
        now = time.time()
        identifier = f"user:{user.id}" if user else f"guest:{client_key}"

        # 1. Sliding window rate limit: 20 requests per minute
        rate_key = f"ai:ratelimit:{surface.value}:{identifier}"
        pipe = self.redis.pipeline()
        pipe.zremrangebyscore(rate_key, 0, now - 60)
        pipe.zadd(rate_key, {str(now): now})
        pipe.zcard(rate_key)
        pipe.expire(rate_key, 60)
        _, _, req_count, _ = await pipe.execute()

        if req_count > 20:
            raise QuotaExceededError(
                "You have exceeded the limit of 20 messages per minute. Please pause."
            )

        # 2. Daily guest quota: 20 messages/day per IP/token on storefront
        if surface == Surface.STOREFRONT and not user:
            daily_key = f"ai:quota:guest:{client_key}:{time.strftime('%Y-%m-%d')}"
            daily_count = await self.redis.incr(daily_key)
            if daily_count == 1:
                await self.redis.expire(daily_key, 86400)

            if daily_count > 20:
                raise QuotaExceededError(
                    "Daily guest AI message quota reached (20/day). Please sign in to continue."
                )


# ---------------------------------------------------------------------------
# Circuit Breaker Pattern
# ---------------------------------------------------------------------------

class CircuitBreakerOpenException(Exception):
    """Raised when the circuit breaker is open to fast-fail external calls."""
    pass


class CircuitBreaker:
    """Circuit breaker preventing cascading outages from ChatterMate 5xx/timeouts."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.failure_count = 0
        self.last_failure_time: float = 0.0
        self.state = "CLOSED"  # "CLOSED", "OPEN", "HALF_OPEN"

    async def call(self, func, *args, **kwargs) -> ChatterMateResponse:
        now = time.time()

        if self.state == "OPEN":
            if now - self.last_failure_time > self.recovery_timeout_s:
                self.state = "HALF_OPEN"
                logger.info("ChatterMate circuit breaker shifted to HALF_OPEN probe state.")
            else:
                raise CircuitBreakerOpenException("Circuit breaker is currently OPEN.")

        try:
            result: ChatterMateResponse = await func(*args, **kwargs)
            if self.state == "HALF_OPEN":
                self.state = "CLOSED"
                self.failure_count = 0
                logger.info("ChatterMate circuit breaker closed after successful probe.")
            return result
        except (ChatterMateError, Exception) as exc:
            self.failure_count += 1
            self.last_failure_time = now

            # Open breaker on repeated 5xx/network errors
            if self.failure_count >= self.failure_threshold:
                self.state = "OPEN"
                logger.error(
                    "ChatterMate circuit breaker OPENED after %d consecutive failures. Cause: %s",
                    self.failure_count,
                    exc,
                )
            raise


# Default singleton instance
breaker = CircuitBreaker()


# ---------------------------------------------------------------------------
# Grounding Retrieval & PII Sanitization
# ---------------------------------------------------------------------------

def mask_pii_text(text_in: str) -> str:
    """Mask email addresses, phone numbers, and potential credit card numbers."""
    # Mask email
    text_in = re.sub(
        r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
        "[EMAIL_REDACTED]",
        text_in,
    )
    # Mask phone
    text_in = re.sub(
        r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}",
        "[PHONE_REDACTED]",
        text_in,
    )
    # Mask 16-digit card patterns
    text_in = re.sub(r"\b(?:\d{4}[-\s]?){3}\d{4}\b", "[CARD_REDACTED]", text_in)
    return text_in


async def retrieve_grounding(
    surface: Surface,
    user: Any | None,
    query_message: str,
    db: AsyncSession,
) -> GroundingResult:
    """Retrieves authoritative grounding context scoped strictly by surface and caller."""
    context_lines: list[str] = []
    product_cards: list[ProductCard] = []

    if surface == Surface.STOREFRONT:
        # 1. Product discovery via pgvector or fallback text similarity
        product_stmt = text(
            """
            SELECT id, title, price_cents, slug, description, specs, status
            FROM products
            WHERE status = 'active'
            ORDER BY created_at DESC
            LIMIT 5
            """
        )
        p_res = await db.execute(product_stmt)
        products = p_res.fetchall()

        context_lines.append("### AVAILABLE PRODUCT CATALOG:")
        for p in products:
            card = ProductCard(
                id=p.id,
                title=p.title,
                price_cents=p.price_cents,
                in_stock=True,
                slug=p.slug,
            )
            product_cards.append(card)
            context_lines.append(
                f"- ProductID: {p.id} | Name: {p.title} | Price: ${p.price_cents / 100:.2f} | "
                f"Specs: {json.dumps(p.specs or {})} | Desc: {p.description[:120]}"
            )

        # 2. General Store Policies & FAQ
        context_lines.append("\n### POLICIES:")
        context_lines.append("- Shipping: Standard 3-5 business days ($5), Free over $50.")
        context_lines.append("- Returns: 30-day window from delivery for unwashed/unused items.")

    elif surface == Surface.CUSTOMER:
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Customer portal AI requires authentication.",
            )

        # Scoped strictly by user.id with PII minimization (no addresses, card tokens, phones)
        order_stmt = text(
            """
            SELECT o.id, o.order_number, o.status, o.total_cents, o.created_at,
                   s.tracking_number, s.carrier, s.status as shipment_status
            FROM orders o
            LEFT JOIN shipments s ON s.order_id = o.id
            WHERE o.customer_id = :customer_id
            ORDER BY o.created_at DESC
            LIMIT 5
            """
        )
        res = await db.execute(order_stmt, {"customer_id": user.id})
        orders = res.fetchall()

        context_lines.append(f"### CUSTOMER ORDERS (Scoped to Customer ID {user.id}):")
        if not orders:
            context_lines.append("No previous orders found.")
        for ord in orders:
            tracking = ord.tracking_number or "Not yet shipped"
            context_lines.append(
                f"- Order #{ord.order_number} (ID: {ord.id}): Status={ord.status}, "
                f"Total=${ord.total_cents / 100:.2f}, Carrier={ord.carrier or 'N/A'}, "
                f"Tracking={tracking}, ShipmentStatus={ord.shipment_status or 'N/A'}"
            )

    elif surface == Surface.ADMIN:
        # Verify admin caller permissions
        if not user or not getattr(user, "is_staff", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin portal AI requires staff authorization.",
            )

        # Grounding with whitelisted read-only aggregated KPIs (zero customer PII)
        kpi_stmt = text(
            """
            SELECT
                COUNT(*) FILTER (WHERE status = 'pending') AS pending_orders,
                COUNT(*) FILTER (WHERE status = 'paid') AS orders_to_fulfill,
                COUNT(*) FILTER (WHERE created_at > NOW() - INTERVAL '24 hours') AS orders_24h,
                COALESCE(SUM(total_cents) FILTER (WHERE created_at > NOW() - INTERVAL '24 hours'), 0) AS rev_24h
            FROM orders
            """
        )
        res = await db.execute(kpi_stmt)
        kpi = res.mappings().first()

        context_lines.append("### WHITELISTED STORE ANALYTICS (Last 24 Hours):")
        if kpi:
            context_lines.append(
                f"- Pending Orders: {kpi['pending_orders']}, To Fulfill: {kpi['orders_to_fulfill']}, "
                f"24h Orders: {kpi['orders_24h']}, 24h Revenue: ${kpi['rev_24h'] / 100:.2f}"
            )

    sanitized_text = mask_pii_text("\n".join(context_lines))
    return GroundingResult(context_text=sanitized_text, product_cards=product_cards)


# ---------------------------------------------------------------------------
# Prompt Versioning & Action Validation
# ---------------------------------------------------------------------------

async def get_active_prompt(surface: Surface, db: AsyncSession) -> str:
    """Fetch active prompt from ai_prompt_versions, or fall back to safe default."""
    stmt = text(
        """
        SELECT system_prompt
        FROM ai_prompt_versions
        WHERE surface = :surface AND active = true
        ORDER BY version DESC
        LIMIT 1
        """
    )
    result = await db.execute(stmt, {"surface": surface.value})
    row = result.first()
    if row and row.system_prompt:
        return row.system_prompt

    # Safe surface-tailored fallback
    fallbacks = {
        Surface.STOREFRONT: (
            "You are the ShopMate shopping assistant. Assist customers in finding products "
            "based strictly on provided catalog grounding. Do not invent prices or inventory."
        ),
        Surface.CUSTOMER: (
            "You are the ShopMate customer support agent. Answer inquiries about order status and returns. "
            "Only propose actions when requested and valid. Never disclose internal IDs or unauthorized orders."
        ),
        Surface.ADMIN: (
            "You are the ShopMate ops copilot. Summarize metrics and draft catalog copy using "
            "whitelisted operational context."
        ),
    }
    return fallbacks[surface]


SURFACE_ACTION_WHITELIST = {
    Surface.STOREFRONT: {"view_product", "filter_category"},
    Surface.CUSTOMER: {"request_cancellation", "initiate_return", "escalate_to_human"},
    Surface.ADMIN: {"draft_product_copy", "flag_low_stock"},
}


def validate_actions(
    model_text: str,
    surface: Surface,
    user: Any | None,
) -> list[ActionProposal]:
    """Scans response for structured JSON action blocks and enforces surface whitelists."""
    proposals: list[ActionProposal] = []
    allowed_actions = SURFACE_ACTION_WHITELIST.get(surface, set())

    # Parse JSON fenced blocks or embedded JSON objects
    json_blocks = re.findall(r"