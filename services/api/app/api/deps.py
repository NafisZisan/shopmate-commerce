"""FastAPI common dependencies for ShopMate Commerce."""

from typing import Annotated, Any
from fastapi import Depends, HTTPException, status
import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings


async def get_db() -> AsyncSession:  # pragma: no cover
    """Yields an async database session."""
    raise NotImplementedError("Replaced by dependency override in tests/app setup")


DbSession = Annotated[AsyncSession, Depends(get_db)]


async def get_redis() -> aioredis.Redis:  # pragma: no cover
    """Yields an async Redis client."""
    raise NotImplementedError("Replaced by dependency override in tests/app setup")


async def get_current_user_optional() -> Any | None:
    """Returns authenticated user or None for guests."""
    return None


async def get_current_user_required() -> Any:
    """Ensures caller is authenticated."""
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required",
    )


async def require_admin_user() -> Any:
    """Ensures caller has staff privileges."""
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Staff authorization required",
    )
