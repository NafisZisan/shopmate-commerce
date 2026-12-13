"""Unit tests for order state transitions.

These tests assume ``OrderService.transition_order_status`` accepts the
arguments shown below and that the service exposes the transition helpers used
in the ShopMate implementation. Adapt the imports or fixture setup if your
project's concrete ORM model names differ.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import app.services.orders as orders_module
from app.services.orders import (
    ConcurrencyVersionMismatchError,
    InvalidOrderStateTransitionError,
    OrderService,
    OrderStatus,
)


class CapturedRow:
    """Constructor substitute for ORM history/audit rows."""

    def __init__(self, **values: object) -> None:
        self.values = values


@pytest.fixture
def order_row() -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid.uuid4(),
        order_number="ORD-TEST-001",
        status=OrderStatus.PENDING,
        version=4,
        items=[],
        updated_at=None,
        cancelled_at=None,
    )


@pytest.fixture
def session() -> MagicMock:
    db = MagicMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = None
    db.execute = AsyncMock(return_value=result)
    db.add = MagicMock()
    db.flush = AsyncMock()
    return db


def set_order_result(session: MagicMock, order: SimpleNamespace) -> None:
    result = MagicMock()
    result.scalar_one_or_none.return_value = order
    session.execute = AsyncMock(return_value=result)


def patch_record_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orders_module, "OrderStatusHistory", CapturedRow)
    monkeypatch.setattr(orders_module, "AuditLog", CapturedRow)


@pytest.mark.asyncio
async def test_valid_transition_writes_history_and_audit_and_increments_version(
    session: MagicMock,
    order_row: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_record_models(monkeypatch)
    set_order_result(session, order_row)
    service = OrderService(session)
    actor_id = uuid.uuid4()

    result = await service.transition_order_status(
        order_id=order_row.id,
        target_status=OrderStatus.CONFIRMED,
        actor_id=actor_id,
        expected_version=4,
        reason="Payment approved",
    )

    assert result is order_row
    assert order_row.status == OrderStatus.CONFIRMED
    assert order_row.version == 5
    assert order_row.updated_at is not None

    inserted = [call.args[0] for call in session.add.call_args_list]
    history = next(
        row for row in inserted
        if isinstance(row, CapturedRow) and "from_status" in row.values
    )
    audit = next(
        row for row in inserted
        if isinstance(row, CapturedRow) and "action" in row.values
    )
    assert history.values["from_status"] == OrderStatus.PENDING
    assert history.values["to_status"] == OrderStatus.CONFIRMED
    assert history.values["actor_id"] == actor_id
    assert history.values["reason"] == "Payment approved"
    assert audit.values["action"] == "order.status_transition"
    assert audit.values["changes"]["from"] == OrderStatus.PENDING
    assert audit.values["changes"]["to"] == OrderStatus.CONFIRMED
    session.flush.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("current", "target"),
    [
        (OrderStatus.PENDING, OrderStatus.SHIPPED),
        (OrderStatus.SHIPPED, OrderStatus.PROCESSING),
        (OrderStatus.COMPLETED, OrderStatus.CANCELLED),
        (OrderStatus.CANCELLED, OrderStatus.CONFIRMED),
    ],
)
async def test_invalid_transition_raises_conflict_without_writes(
    session: MagicMock,
    order_row: SimpleNamespace,
    current: OrderStatus,
    target: OrderStatus,
) -> None:
    order_row.status = current
    set_order_result(session, order_row)
    service = OrderService(session)

    with pytest.raises(InvalidOrderStateTransitionError):
        await service.transition_order_status(
            order_id=order_row.id,
            target_status=target,
            actor_id=uuid.uuid4(),
            expected_version=order_row.version,
            reason="test transition",
        )

    session.add.assert_not_called()
    session.flush.assert_not_awaited()
    assert order_row.status == current


@pytest.mark.asyncio
async def test_stale_expected_version_raises_conflict_without_writes(
    session: MagicMock,
    order_row: SimpleNamespace,
) -> None:
    set_order_result(session, order_row)
    service = OrderService(session)

    with pytest.raises(ConcurrencyVersionMismatchError):
        await service.transition_order_status(
            order_id=order_row.id,
            target_status=OrderStatus.CONFIRMED,
            actor_id=uuid.uuid4(),
            expected_version=order_row.version - 1,
            reason="stale client version",
        )

    session.add.assert_not_called()
    session.flush.assert_not_awaited()
    assert order_row.status == OrderStatus.PENDING
    assert order_row.version == 4


@pytest.mark.asyncio
async def test_customer_can_cancel_pending_order_and_releases_reservation(
    session: MagicMock,
    order_row: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_record_models(monkeypatch)
    set_order_result(session, order_row)
    service = OrderService(session)
    release_inventory = AsyncMock()
    monkeypatch.setattr(service, "_release_reserved_inventory", release_inventory)
    actor_id = uuid.uuid4()

    await service.transition_order_status(
        order_id=order_row.id,
        target_status=OrderStatus.CANCELLED,
        actor_id=actor_id,
        expected_version=4,
        reason="Customer requested cancellation",
        is_customer=True,
        warehouse_id=uuid.uuid4(),
    )

    assert order_row.status == OrderStatus.CANCELLED
    assert order_row.cancelled_at is not None
    assert order_row.version == 5
    release_inventory.assert_awaited_once()

    history = next(
        call.args[0]
        for call in session.add.call_args_list
        if isinstance(call.args[0], CapturedRow)
        and "from_status" in call.args[0].values
    )
    assert history.values["actor_id"] == actor_id


@pytest.mark.asyncio
async def test_customer_cannot_move_order_to_processing(
    session: MagicMock,
    order_row: SimpleNamespace,
) -> None:
    order_row.status = OrderStatus.CONFIRMED
    set_order_result(session, order_row)
    service = OrderService(session)

    with pytest.raises(InvalidOrderStateTransitionError):
        await service.transition_order_status(
            order_id=order_row.id,
            target_status=OrderStatus.PROCESSING,
            actor_id=uuid.uuid4(),
            expected_version=order_row.version,
            reason="customer attempt",
            is_customer=True,
        )

    session.add.assert_not_called()
    session.flush.assert_not_awaited()


@pytest.mark.asyncio
async def test_processing_transition_commits_reserved_inventory(
    session: MagicMock,
    order_row: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_record_models(monkeypatch)
    order_row.status = OrderStatus.CONFIRMED
    set_order_result(session, order_row)
    service = OrderService(session)
    commit_inventory = AsyncMock()
    monkeypatch.setattr(service, "_commit_reserved_inventory", commit_inventory)

    await service.transition_order_status(
        order_id=order_row.id,
        target_status=OrderStatus.PROCESSING,
        actor_id=uuid.uuid4(),
        expected_version=4,
        reason="Picking started",
    )

    assert order_row.status == OrderStatus.PROCESSING
    assert order_row.version == 5
    commit_inventory.assert_awaited_once()
