"""One account at launch. No write protocol, keys or order IDs in the UI."""

from __future__ import annotations

import hmac
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from urllib.parse import urlencode

from signal_foundry.capital.desk import now
from signal_foundry.capital.performance import Mode, Portfolio, holdings, summarize
from signal_foundry.capital.ticket import digest, require
from signal_foundry.capital.wire import Budget, LiveReads, live_keys
from signal_foundry.trading.alpaca import HTTPS, credentials
from signal_foundry.trading.market_time import EASTERN
from signal_foundry.trading.models import Clock


def _fills(get: Callable[[str], Any], day: date) -> list[dict[str, Any]]:
    """At most four 100-fill pages. A full fourth page remains inconclusive."""
    # The API filters by creation time. Request from just before Eastern
    # midnight and separately check every execution's transaction date.
    start = datetime.combine(day, time.min, EASTERN) - timedelta(seconds=1)
    query = {
        "activity_types": "FILL",
        "after": start.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "direction": "asc",
        "page_size": "100",
    }
    rows: list[dict[str, Any]] = []
    for _ in range(4):
        page = get("/v2/account/activities?" + urlencode(query))
        require(
            isinstance(page, list)
            and len(page) <= 100
            and all(isinstance(r, dict) for r in page),
            "watch_data",
            "Invalid fill history.",
        )
        rows.extend(page)
        if len(page) < 100:
            break
        cursor = page[-1]["id"]
        require(
            isinstance(cursor, str)
            and bool(re.fullmatch(r"[a-zA-Z0-9:_-]{1,128}", cursor)),
            "watch_cursor",
            "Invalid activity cursor.",
        )
        query["page_token"] = cursor
    return rows


def _verify(get: Callable[[str], Any], number: str) -> bool:
    account = get("/v2/account")
    account_id = account["account_number"]
    require(
        isinstance(account_id, str)
        and bool(re.fullmatch("[a-zA-Z0-9_-]{1,64}", account_id))
        and hmac.compare_digest(digest(account_id), number)
        and account["currency"] == "USD",
        "watch_identity",
        "Check the selected account number and currency.",
    )
    flags = ("account_blocked", "trading_blocked", "trade_suspended_by_user")
    require(
        all(type(account[key]) is bool for key in flags),
        "watch_restriction",
        "Unknown account restrictions.",
    )
    return account["status"] != "ACTIVE" or any(account[key] for key in flags)


def sample(get: Callable[[str], Any], mode: Mode, number: str) -> Portfolio:
    """Do not present a non-atomic change in holdings as a new trading gain."""
    start = now()
    restricted = _verify(get, number)
    date = start.astimezone(EASTERN).date()
    first = holdings(get("/v2/positions"))
    filled = _fills(get, date)
    last = holdings(get("/v2/positions"))
    row = get("/v2/clock")
    clock = Clock(
        at=row["timestamp"],
        is_open=row["is_open"],
        next_open=row["next_open"],
        next_close=row["next_close"],
    )
    end = now()
    require(
        timedelta(0) <= end - start < timedelta(seconds=9)
        and abs(end - clock.at) < timedelta(seconds=5)
        and date == clock.at.astimezone(EASTERN).date(),
        "watch_stale",
        "Discarding stale or cross-date account data.",
    )
    require(
        [(p.symbol, p.shares, p.average) for p in first]
        == [(p.symbol, p.shares, p.average) for p in last],
        "watch_changed",
        "Holdings changed while reading the account. Await a fresh snapshot.",
    )
    return summarize(mode, clock.at, clock.is_open, restricted, last, filled)


def read_account(mode: Mode, budget: Budget, number: str) -> Portfolio:
    """Only credentials for the requested environment are ever resolved."""
    if mode == "alpaca-live":
        return sample(LiveReads(live_keys(), budget).get, mode, number)
    require(mode == "alpaca-paper", "watch_environment", "Choose one explicit account.")
    paper = HTTPS(budget, credentials())

    def read(path: str) -> Any:
        from urllib.parse import parse_qsl

        route, _, query = path.partition("?")
        return paper.request("paper", "GET", route, query=dict(parse_qsl(query)))

    return sample(read, mode, number)
