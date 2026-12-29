"""Normalize live Alpaca REST records without exposing identifiers or keys.

The reader validates the independent account number before returning any
summary. The order interface additionally binds an approved account digest.
"""

from __future__ import annotations

import hmac
import re
from collections.abc import Callable
from datetime import timedelta
from typing import Any, Literal

from pydantic import Field

from signal_foundry.boundary import FoundryError
from signal_foundry.capital.desk import Book, now
from signal_foundry.capital.ticket import Mandate, Observation, Ticket, digest, require
from signal_foundry.capital.wire import LiveKeys, LiveReads, OrderWire
from signal_foundry.trading.alpaca import order
from signal_foundry.trading.models import (
    Account,
    Clock,
    Instant,
    Order,
    Position,
    Quote,
    Record,
)


class Inspection(Record):
    environment: Literal["alpaca-live-read-only"] = "alpaca-live-read-only"
    matching_account: Literal[True] = True
    live_authorized: Literal[False] = False
    market_open: bool = Field(strict=True)
    observed_at: Instant
    restricted: bool = Field(strict=True)
    positions: int = Field(ge=0, le=100, strict=True)
    working_orders: int = Field(ge=0, le=100, strict=True)


def _list(rows: Any) -> list[dict[str, Any]]:
    if (
        not isinstance(rows, list)
        or len(rows) > 100
        or any(not isinstance(r, dict) for r in rows)
    ):
        raise FoundryError("live_contract", "Unexpected broker inventory.")
    return rows


def _positions(rows: Any) -> tuple[Position, ...]:
    result = []
    for row in _list(rows):
        require(
            row["side"] == "long" and row["asset_class"] == "us_equity",
            "live_position",
            "Unsupported short or non-equity position.",
        )
        result.append(
            Position(
                symbol=row["symbol"],
                quantity=row["qty"],
                market_value=row["market_value"],
            )
        )
    return tuple(result)


def _account(reader: LiveReads, number: str) -> Account:
    at = now()
    row = reader.get("/v2/account")
    matches = (
        isinstance(row["account_number"], str)
        and bool(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", row["account_number"]))
        and hmac.compare_digest(digest(row["account_number"]), number)
    )
    require(matches, "live_identity", "Verify the dedicated live account number.")
    fields = ("account_blocked", "trading_blocked", "trade_suspended_by_user")
    require(
        isinstance(row["id"], str)
        and bool(re.fullmatch(r"[0-9a-fA-F-]{36}", row["id"]))
        and row["currency"] == "USD"
        and all(type(row[k]) is bool for k in fields),
        "live_contract",
        "Cannot verify the broker account contract.",
    )
    return Account(
        digest=digest("alpaca-live:" + number + ":" + row["id"]),
        cash=row["cash"],
        equity=row["equity"],
        buying_power=row["buying_power"],
        observed_at=at,
        blocked=row["status"] != "ACTIVE" or any(row[k] for k in fields),
        positions=_positions(reader.get("/v2/positions")),
    )


def _working(reader: LiveReads) -> int:
    return len(_list(reader.get("/v2/orders?status=open&limit=101&nested=false")))


def _clock(reader: LiveReads) -> Clock:
    row = reader.get("/v2/clock")
    clock = Clock(
        at=row["timestamp"],
        is_open=row["is_open"],
        next_open=row["next_open"],
        next_close=row["next_close"],
    )
    require(
        abs(now() - clock.at) < timedelta(seconds=5)
        and clock.next_close > clock.at
        and clock.next_open > clock.at,
        "live_clock",
        "Broker clock is stale or inconsistent.",
    )
    return clock


def inspect(reader: LiveReads, number: str) -> Inspection:
    """Four GETs, no quotes or account values returned to the parent process."""
    account = _account(reader, number)
    working = _working(reader)
    clock = _clock(reader)
    require(
        timedelta(0) <= now() - account.observed_at < timedelta(seconds=10),
        "live_stale",
        "Inspection took too long. No conclusion is available.",
    )
    return Inspection(
        market_open=clock.is_open,
        observed_at=account.observed_at,
        positions=len(account.positions),
        working_orders=working,
        restricted=account.blocked,
    )


def _quote(reader: LiveReads, symbol: str) -> Quote:
    response = reader.get(f"/v2/stocks/quotes/latest?symbols={symbol}&feed=sip")
    quotes = response["quotes"]
    require(
        isinstance(quotes, dict) and set(quotes) == {symbol},
        "live_quote",
        "No matching consolidated quote.",
    )
    q = quotes[symbol]
    return Quote.model_validate(
        dict(
            at=q["t"],
            bid=str(q["bp"]),
            ask=str(q["ap"]),
            bid_size=str(q["bs"]),
            ask_size=str(q["as"]),
        )
    )


class LiveVenue:
    """Locked until an independently reviewed mandate exists. No recovery by retry."""

    def __init__(
        self, keys: LiveKeys, book: Book, mandate: Mandate, number: str
    ) -> None:
        self._wire = OrderWire(keys, book, mandate)
        self._number = number
        self._m = mandate
        self._book = book

    def snapshot(self) -> Observation:
        m = self._m
        account = _account(self._wire, self._number)
        require(account.digest == m.account, "live_identity", "The account changed.")
        asset = self._wire.get("/v2/assets/" + m.symbol)
        active = (
            asset["symbol"] == m.symbol
            and asset["class"] == "us_equity"
            and asset["status"] == "active"
            and asset["tradable"] is True
        )
        return Observation(
            environment="alpaca-live",
            symbol=m.symbol,
            account=account,
            tradable=active,
            open_orders=_working(self._wire),
            clock=_clock(self._wire),
            quote=_quote(self._wire, m.symbol),
        )

    def submit(self, ticket: Ticket, claim: Callable[[], None]) -> Order:
        return order(self._wire.transmit(ticket, claim))

    def lookup(self, ticket: Ticket) -> Order | None:
        require(
            ticket.mandate == self._m.identity, "live_binding", "Wrong order mandate."
        )
        result = self._wire.get(
            "/v2/orders:by_client_order_id?client_order_id="
            + ticket.intent.client_order_id
        )
        return None if result is None else order(result)
