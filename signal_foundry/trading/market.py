"""Operator-started, read-only paper market checks.

A worker owns the journal lock across one attempt. Six fixed GET requests
serve 3–5 labels. Neither CLI status nor a page load starts the transport.
Quotes are for inspection only and never enter forecasts or order admission.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

from pydantic import Field, ValidationError

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.alpaca import Alpaca
from signal_foundry.trading.models import (
    Instant,
    MarketRow,
    MarketSnapshot,
    MarketView,
    Nonnegative,
    PaperConfig,
    Quote,
    Record,
    ReportedTrade,
)
from signal_foundry.trading.store import Journal


class _Attempt(Record):
    at: Instant
    reads: int = Field(ge=1, le=5000, strict=True)


class _Level(Record):
    at: Instant
    bid: Nonnegative
    bid_size: Nonnegative
    ask: Nonnegative
    ask_size: Nonnegative


def _book(symbol: str, row: object) -> MarketRow:
    if not isinstance(row, dict):
        raise ValueError("Invalid book")
    book = _Level.model_validate(
        {
            "at": row["t"],
            "bid": str(row["bp"]),
            "bid_size": str(row["bs"]),
            "ask": str(row["ap"]),
            "ask_size": str(row["as"]),
        }
    )
    bid = book.bid > 0 and book.bid_size > 0
    ask = book.ask > 0 and book.ask_size > 0
    if not bid or not ask:
        return MarketRow(
            symbol=symbol,
            state="one_sided" if bid or ask else "empty",
            at=book.at,
            quote=None,
        )
    return MarketRow(
        symbol=symbol,
        state="two_sided",
        at=book.at,
        quote=Quote.model_validate(book.wire()),
    )


def _feed(
    broker: Alpaca, cfg: PaperConfig, kind: Literal["quotes", "trades"]
) -> dict[str, object]:
    symbols = cfg.plan.symbols
    response = broker.transport.request(
        "data",
        "GET",
        f"/v2/stocks/{kind}/latest",
        query={"symbols": ",".join(symbols), "feed": cfg.plan.feed},
    )
    entries = response.get(kind) if isinstance(response, dict) else None
    if not isinstance(entries, dict) or not entries.keys() <= set(symbols):
        raise FoundryError("market_universe", "Unexpected market feed response.", 502)
    return entries


def _quotes(broker: Alpaca, cfg: PaperConfig) -> tuple[MarketRow, ...]:
    books = _feed(broker, cfg, "quotes")
    trades = _feed(broker, cfg, "trades")
    rows = []
    for name in cfg.plan.symbols:
        row = (
            _book(name, books[name])
            if name in books
            else MarketRow(symbol=name, state="missing", at=None, quote=None)
        )
        if name in trades:
            print_row = trades[name]
            if not isinstance(print_row, dict):
                raise ValueError("Invalid last trade")
            trade = ReportedTrade.model_validate(
                {"at": print_row["t"], "price": str(print_row["p"])}
            )
            row = row.model_copy(update={"trade": trade})
        rows.append(row)
    return tuple(rows)


def _admit(journal: Journal, config: PaperConfig) -> None:
    if (
        config.enabled
        or config.account_digest == "0" * 64
        or journal.get("stopped")
        or journal.get("state") != "initialized"
        or journal.order_keys()
    ):
        raise FoundryError(
            "market_profile",
            "Use a bound, disabled paper profile with a fresh observation journal.",
            409,
        )


def _reserve(journal: Journal, at: datetime) -> None:
    raw = journal.get("market_attempt")
    prior = _Attempt.model_validate(raw) if raw is not None else None
    if prior and (at - prior.at).total_seconds() < 5:
        raise FoundryError(
            "market_cadence", "Wait five seconds between market checks.", 429
        )
    if prior and prior.reads >= 5000:
        raise FoundryError("market_capacity", "Archive the observation profile.", 409)
    attempt = _Attempt(at=at, reads=prior.reads + 1 if prior else 1)
    journal.set("market_attempt", attempt.wire(), kind="market_request")


def refresh(
    journal: Journal, config: PaperConfig, connect: Callable[[], Alpaca]
) -> None:
    """Read only after identity and lock checks by the worker. No broker retries.

    Reserve the interval before Keychain access. Abort if the observed account
    differs, a local hold races with the read or provider data is ambiguous.
    The previous good sample retains its original timestamp on failure.
    """
    _admit(journal, config)
    started = datetime.now(UTC)
    _reserve(journal, started)
    broker = connect()
    account = broker.account()
    if (
        account.digest != config.account_digest
        or account.blocked
        or account.positions
        or broker.open_orders()
    ):
        raise FoundryError(
            "market_account",
            "Check the bound paper account, restrictions, positions and orders.",
            409,
        )
    try:
        rows = _quotes(broker, config)
        clock = broker.clock()
        current = MarketSnapshot(
            requested_at=started,
            received_at=datetime.now(UTC),
            clock=clock,
            feed=config.plan.feed,
            rows=rows,
        )
    except (ValidationError, KeyError, ValueError, TypeError, ArithmeticError) as exc:
        raise FoundryError(
            "market_data",
            "Check the clock and quote data. The previous read is historical.",
            502,
        ) from exc
    _admit(journal, config)
    journal.set("market_snapshot", current.wire(), kind="market_observed")


def cached(journal: Journal, config: PaperConfig) -> MarketView:
    """Project the last local attempt in O(watchlist size) without a network call."""
    raw = journal.get("market_snapshot")
    last = MarketSnapshot.model_validate(raw) if raw is not None else None
    request = journal.get("market_attempt")
    attempt = _Attempt.model_validate(request) if request is not None else None
    if last and (
        not attempt
        or last.requested_at > attempt.at
        or last.feed != config.plan.feed
        or tuple(row.symbol for row in last.rows) != config.plan.symbols
    ):
        raise FoundryError(
            "market_identity", "The saved market observation differs.", 409
        )
    return MarketView(
        snapshot=last,
        pending_or_failed=bool(
            attempt and (not last or last.requested_at != attempt.at)
        ),
        reads=attempt.reads if attempt else 0,
    )
