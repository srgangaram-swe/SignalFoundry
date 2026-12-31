"""Read-only long-equity monitor. No order IDs leave this process.

Match purchases to sales in fill order, using first in, first out within
one Eastern date. A partial sale closes one or more lots. An opening balance
or a mismatch invalidates session profit, never the reported holdings.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, localcontext
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, PlainSerializer, WithJsonSchema

from signal_foundry.capital.ticket import require
from signal_foundry.trading.market_time import EASTERN
from signal_foundry.trading.models import (
    Instant,
    Record,
    Side,
    Symbol,
)

Mode = Literal["alpaca-paper", "alpaca-live"]
ZERO = Decimal(0)
MAX_FILLS = 399
Problem = Literal[
    "incomplete", "carried_or_changed", "ambiguous_sequence", "unsupported"
]


def _decimal(value: object) -> Decimal:
    text = format(value, "f") if isinstance(value, Decimal) else value
    if not isinstance(text, str) or not re.fullmatch(
        r"-?[0-9]{1,18}(?:[.][0-9]{1,12})?", text
    ):
        raise ValueError("Invalid broker decimal")
    return Decimal(text)


Amount = Annotated[
    Decimal,
    BeforeValidator(_decimal),
    PlainSerializer(lambda v: format(v, "f"), return_type=str, when_used="json"),
    WithJsonSchema(
        {"type": "string", "pattern": r"^-?[0-9]{1,18}(?:[.][0-9]{1,12})?$"}
    ),
]
Positive = Annotated[Amount, Field(gt=0)]


class Holding(Record):
    symbol: Symbol
    shares: Positive
    average: Positive
    mark: Positive
    market_value: Positive
    unrealized: Amount


class Fill(Record):
    symbol: Symbol
    side: Side
    at: Instant
    shares: Positive
    price: Positive
    reference: Annotated[str, Field(pattern=r"^[A-Za-z0-9:_\-]{1,128}$")]


class Realization(Record):
    symbol: Symbol
    opened: Instant
    closed: Instant
    shares: Positive
    entry: Positive
    exit: Positive
    profit: Amount
    cumulative: Amount


class SnapshotRequest(Record):
    """Empty by design. Only the operator can choose an account at process startup."""


class Portfolio(Record):
    environment: Literal["disconnected", "alpaca-paper", "alpaca-live"]
    read_only: Literal[True] = True
    observed_at: Instant | None = None
    started: Instant | None = None
    market_open: bool | None = Field(default=None, strict=True)
    restricted: bool | None = Field(default=None, strict=True)
    holdings: tuple[Holding, ...] = Field(default=(), max_length=100)
    ledger: tuple[Realization, ...] = Field(default=(), max_length=MAX_FILLS)
    fills: int = Field(default=0, ge=0, le=400)
    realized: Amount | None = None
    unrealized: Amount | None = None
    total: Amount | None = None
    problem: Problem | None = None


@dataclass
class _Lot:
    fill: Fill
    remaining: Decimal


def holdings(raw: Any) -> tuple[Holding, ...]:
    require(
        isinstance(raw, list) and len(raw) <= 100,
        "watch_capacity",
        "Check broker holdings directly.",
    )
    result = []
    for row in raw:
        require(
            row["asset_class"] == "us_equity" and row["side"] == "long",
            "watch_unsupported",
            "Only long US equity positions can be monitored.",
        )
        result.append(
            Holding(
                symbol=row["symbol"],
                shares=row["qty"],
                average=row["avg_entry_price"],
                mark=row["current_price"],
                market_value=row["market_value"],
                unrealized=row["unrealized_pl"],
            )
        )
    require(
        len({p.symbol for p in result}) == len(result),
        "watch_duplicate",
        "Broker returned duplicate positions.",
    )
    return tuple(sorted(result, key=lambda p: p.symbol))


def _bounded(value: Decimal) -> Decimal:
    # Preserve sub-cent executions. Round only for the bounded output schema.
    return value.quantize(Decimal("0.000000000001"))


def _fifo(
    fills: tuple[Fill, ...], positions: tuple[Holding, ...]
) -> tuple[tuple[Realization, ...], Decimal, Decimal] | None:
    """Each lot is enqueued once and exhausted at most once. O(fills + positions)."""
    lots: dict[str, deque[_Lot]] = defaultdict(deque)
    ledger = []
    pnl = ZERO
    for row in fills:
        queue = lots[row.symbol]
        if row.side == "buy":
            queue.append(_Lot(row, row.shares))
            continue
        left = row.shares
        while left:
            if not queue:
                return None
            lot = queue[0]
            used = min(left, lot.remaining)
            gain = used * (row.price - lot.fill.price)
            pnl += gain
            ledger.append(
                Realization(
                    symbol=row.symbol,
                    opened=lot.fill.at,
                    closed=row.at,
                    shares=used,
                    entry=lot.fill.price,
                    exit=row.price,
                    profit=_bounded(gain),
                    cumulative=_bounded(pnl),
                )
            )
            left -= used
            lot.remaining -= used
            if not lot.remaining:
                queue.popleft()
    current = {p.symbol: p.shares for p in positions}
    if current != {s: sum(lot.remaining for lot in q) for s, q in lots.items() if q}:
        return None
    marked = sum(
        (
            lot.remaining * (p.mark - lot.fill.price)
            for p in positions
            for lot in lots[p.symbol]
        ),
        ZERO,
    )
    return tuple(ledger), pnl, marked


def summarize(
    mode: Mode,
    at: datetime,
    opened: bool,
    blocked: bool,
    positions: tuple[Holding, ...],
    rows: list[dict[str, Any]],
) -> Portfolio:
    """Refuse misleading session totals on unsupported or ambiguous input."""
    require(len(rows) <= 400, "watch_capacity", "Activity limit exceeded.")
    base = Portfolio(
        environment=mode,
        observed_at=at,
        market_open=opened,
        restricted=blocked,
        holdings=positions,
        fills=len(rows),
    )

    def unavailable(why: Problem) -> Portfolio:
        return base.model_copy(update={"problem": why})

    if len(rows) > MAX_FILLS:
        return unavailable("incomplete")
    if any(
        row.get("activity_type") != "FILL"
        or row.get("side") not in {"buy", "sell"}
        or row.get("type") not in {"fill", "partial_fill"}
        for row in rows
    ):
        return unavailable("unsupported")
    fills = tuple(
        Fill(
            symbol=r["symbol"],
            side=r["side"],
            shares=r["qty"],
            at=r["transaction_time"],
            price=r["price"],
            reference=r["id"],
        )
        for r in rows
    )
    day = at.astimezone(EASTERN).date()
    if any(f.at > at or f.at.astimezone(EASTERN).date() != day for f in fills):
        return unavailable("incomplete")
    if (
        len({f.reference for f in fills}) != len(fills)
        or len({(f.symbol, f.at) for f in fills}) != len(fills)
        or any(b.at < a.at for a, b in zip(fills, fills[1:], strict=False))
    ):
        return unavailable("ambiguous_sequence")
    with localcontext() as money:
        money.prec = 64
        matched = _fifo(fills, positions)
        if matched is None:
            return unavailable("carried_or_changed")
        ledger, realized, unrealized = matched
        return Portfolio.model_validate(
            {
                **base.wire(),
                "started": fills[0].at if fills else None,
                "ledger": ledger,
                "realized": _bounded(realized),
                "unrealized": _bounded(unrealized),
                "total": _bounded(realized + unrealized),
            }
        )
