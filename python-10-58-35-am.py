"""AI Gateway module for ShopMate Commerce.

Handles:
- Surface-scoped grounding (pgvector semantic search, orders, whitelisted admin KPIs)
- Sliding-window rate limiting and guest quotas via Redis
- Circuit-breaker fault isolation around ChatterMateClient
- PII scrubbing (emails, phones, card patterns)
- Action proposal validation against per-surface whitelists
- Audit ledger logging in ai_usage
"""

from __future__ import annotations

import enum
import json
import logging
import re
import time
from typing import Any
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
# Domain Models & DTOs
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
        description="Client identifier (IP or cart_token cookie) for guest quota tracking",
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
    """Enforces sliding-window RPM and guest daily message limits in Redis."""

    def __init__(self, redis: aioredis.Redis):
        self.redis = redis

    async def check(
        self,
        surface: Surface,
        user: Any | None,
        client_key: str,
    ) -> None:
        now = time.time()
        identifier = f"user:{user.id}" if user else f"guest:{client_key}"

        # 1. 20 requests per minute sliding window across all surfaces
        rate_key = f"ai:ratelimit:{surface.value}:{identifier}"
        pipe = self.redis.pipeline()
        pipe.zremrangebyscore(rate_key, 0, now - 60)
        pipe.zadd(rate_key, {str(now): now})
        pipe.zcard(rate_key)
        pipe.expire(rate_key, 60)
        _, _, req_count, _ = await pipe.execute()

        if req_count > 20:
            raise QuotaExceededError(
                "You have exceeded the rate limit (20 req/min). Please pause briefly."
            )

        # 2. Daily guest quota: 20 messages/day on storefront
        if surface == Surface.STOREFRONT and not user:
            daily_key = f"ai:quota:guest:{client_key}:{time.strftime('%Y-%m-%d')}"
            daily_count = await self.redis.incr(daily_key)
            if daily_count == 1:
                await self.redis.expire(daily_key, 86400)

            if daily_count > 20:
                raise QuotaExceededError(
                    "Daily guest message quota reached (20/day). Please sign in to continue."
                )


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------

class CircuitBreakerOpenException(Exception):
    """Raised when the circuit breaker is open to prevent upstream hammering."""


class CircuitBreaker:
    """Monitors ChatterMateClient failures and fast-fails when unhealthy."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.failure_count = 0
        self.last_failure_time: float = 0.0
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN

    async def call(self, func, *args, **kwargs) -> ChatterMateResponse:
        now = time.time()

        if self.state == "OPEN":
            if now - self.last_failure_time > self.recovery_timeout_s:
                self.state = "HALF_OPEN"
                logger.info("ChatterMate circuit breaker entered HALF_OPEN state.")
            else:
                raise CircuitBreakerOpenException("Circuit breaker is OPEN.")

        try:
            result: ChatterMateResponse = await func(*args, **kwargs)
            if self.state == "HALF_OPEN":
                self.state = "CLOSED"
                self.failure_count = 0
                logger.info("ChatterMate circuit breaker closed after successful probe.")
            return result
        except Exception as exc:
            self.failure_count += 1
            self.last_failure_time = now
            if self.failure_count >= self.failure_threshold:
                self.state = "OPEN"
                logger.error(
                    "ChatterMate circuit breaker OPENED after %d consecutive failures: %s",
                    self.failure_count,
                    exc,
                )
            raise


breaker = CircuitBreaker()


# ---------------------------------------------------------------------------
# PII Scrubbing & Grounding
# ---------------------------------------------------------------------------

def mask_pii_text(text_in: str) -> str:
    """Masks emails, phone numbers, and payment card numbers before AI processing."""
    # Email
    text_in = re.sub(
        r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
        "[EMAIL_REDACTED]",
        text_in,
    )
    # Phone
    text_in = re.sub(
        r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}",
        "[PHONE_REDACTED]",
        text_in,
    )
    # 16-digit card numbers
    text_in = re.sub(r"\b(?:\d{4}[-\s]?){3}\d{4}\b", "[CARD_REDACTED]", text_in)
    return text_in


async def retrieve_grounding(
    surface: Surface,
    user: Any | None,
    query_message: str,
    db: AsyncSession,
    query_embedding: list[float] | None = None,
) -> GroundingResult:
    """Retrieves authoritative grounding context strictly scoped to the surface and caller."""
    context_lines: list[str] = []
    product_cards: list[ProductCard] = []

    if surface == Surface.STOREFRONT:
        # pgvector top-k semantic search if embeddings are available; fallback to recency
        if query_embedding:
            product_stmt = text(
                """
                SELECT p.id, p.title, p.price_cents, p.slug, p.description, p.specs,
                       (1 - (pe.embedding <=> :embedding::vector)) AS similarity
                FROM products p
                JOIN product_embeddings pe ON pe.product_id = p.id
                WHERE p.status = 'active'
                ORDER BY pe.embedding <=> :embedding::vector
                LIMIT 4
                """
            )
            p_res = await db.execute(product_stmt, {"embedding": str(query_embedding)})
        else:
            product_stmt = text(
                """
                SELECT id, title, price_cents, slug, description, specs, 1.0 AS similarity
                FROM products
                WHERE status = 'active'
                ORDER BY created_at DESC
                LIMIT 4
                """
            )
            p_res = await db.execute(product_stmt)

        products = p_res.fetchall()
        context_lines.append("### CATALOG PRODUCTS (Authoritative DB Source):")
        for p in products:
            product_cards.append(
                ProductCard(
                    id=p.id,
                    title=p.title,
                    price_cents=p.price_cents,
                    in_stock=True,
                    slug=p.slug,
                )
            )
            context_lines.append(
                f"- ProductID: {p.id} | Name: {p.title} | Price: ${p.price_cents / 100:.2f} | "
                f"Specs: {json.dumps(p.specs or {})} | Summary: {p.description[:140]}"
            )

        # Policy grounding
        context_lines.append("\n### STORE POLICIES:")
        context_lines.append("- Shipping: Standard (3-5 days) $5.00, Free on orders over $50.")
        context_lines.append("- Returns: 30 days from delivery; items must be unused/unwashed.")

    elif surface == Surface.CUSTOMER:
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Customer portal AI requires authentication.",
            )

        # Strictly scoped by customer_id with PII redaction
        order_stmt = text(
            """
            SELECT o.id, o.order_number, o.status, o.total_cents, o.created_at,
                   s.tracking_number, s.carrier, s.status AS shipment_status
            FROM orders o
            LEFT JOIN shipments s ON s.order_id = o.id
            WHERE o.customer_id = :customer_id
            ORDER BY o.created_at DESC
            LIMIT 5
            """
        )
        res = await db.execute(order_stmt, {"customer_id": user.id})
        orders = res.fetchall()

        context_lines.append(f"### CUSTOMER ORDERS (Scoped to Customer {user.id}):")
        if not orders:
            context_lines.append("No orders found for this account.")
        for ord in orders:
            tracking = ord.tracking_number or "Not yet shipped"
            context_lines.append(
                f"- Order #{ord.order_number} (ID: {ord.id}): Status={ord.status}, "
                f"Total=${ord.total_cents / 100:.2f}, Carrier={ord.carrier or 'N/A'}, "
                f"Tracking={tracking}, ShipmentStatus={ord.shipment_status or 'N/A'}"
            )

    elif surface == Surface.ADMIN:
        if not user or not getattr(user, "is_staff", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin portal AI requires staff authorization.",
            )

        kpi_stmt = text(
            """
            SELECT
                COUNT(*) FILTER (WHERE status = 'pending') AS pending_orders,
                COUNT(*) FILTER (WHERE status = 'confirmed') AS orders_to_pack,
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
                f"- Pending Orders: {kpi['pending_orders']}, To Pack: {kpi['orders_to_pack']}, "
                f"24h Orders: {kpi['orders_24h']}, 24h Revenue: ${kpi['rev_24h'] / 100:.2f}"
            )

    sanitized_text = mask_pii_text("\n".join(context_lines))
    return GroundingResult(context_text=sanitized_text, product_cards=product_cards)


# ---------------------------------------------------------------------------
# Prompt Versioning & Action Whitelisting
# ---------------------------------------------------------------------------

async def get_active_prompt(surface: Surface, db: AsyncSession) -> str:
    """Retrieves active prompt from ai_prompt_versions with fallback."""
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

    fallbacks = {
        Surface.STOREFRONT: (
            "You are the ShopMate shopping assistant. Assist customers with products and policies. "
            "Use only catalog grounding; never hallucinate prices or inventory. "
            "Suggest actions in