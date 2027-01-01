"""Public option quotes from Deribit. No key, no account, and nothing that can trade.

Quotes are for this computer's own use. The venue does not allow publishing them or
anything derived from them, so never commit or serve what this returns.
"""

from __future__ import annotations

import http.client
import math
import re
import ssl
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final, Protocol
from urllib.parse import quote, urlencode

from signal_foundry.boundary import MAX_EVIDENCE_BYTES, FoundryError, decode
from signal_foundry.trading.put_rule import DELIVERY, SALE_FEE, Put

HOST: Final = "www.deribit.com"
LOT: Final = 0.01  # Coins. The dollar-settled contract; the other needs ten times it.
FRESH: Final = timedelta(minutes=2)
_NAME: Final = re.compile(
    r"BTC_USDC-([1-9][0-9]?)([A-Z]{3})([0-9]{2})-([1-9][0-9]{2,6})-P"
)
_MONTHS: Final = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
# What every contract must say about itself. Anything else is a different product.
_TERMS: Final = {
    "kind": "option",
    "option_type": "put",
    "instrument_type": "linear",
    "price_index": "btc_usdc",
    "base_currency": "BTC",
    "quote_currency": "USDC",
    "settlement_currency": "USDC",
}
Get = Callable[[str, dict[str, str]], object]


class Unusable(Exception):
    """The venue did not answer, or its answer cannot be trusted. Try again later."""


@dataclass(frozen=True, slots=True)
class Quote:
    """What the venue showed for one put, in dollars for one coin."""

    name: str
    at: datetime
    spot: float
    mark: float
    bid: float | None
    size: float  # Coins wanted at the bid.


def listed(name: str) -> Put:
    """Read strike and delivery time from a contract's name, or raise ValueError."""
    parts = _NAME.fullmatch(name)
    if parts is None or parts[2] not in _MONTHS:
        raise ValueError("Not one of the contracts this program follows")
    day = date(2000 + int(parts[3]), _MONTHS.index(parts[2]) + 1, int(parts[1]))
    return Put(name, float(parts[4]), datetime.combine(day, DELIVERY))


def name_for(strike: int, expiry: datetime) -> str:
    """Write a contract's name as the venue does."""
    month = _MONTHS[expiry.month - 1]
    return f"BTC_USDC-{expiry.day}{month}{expiry:%y}-{strike}-P"


def fresh(quote: Quote, received: datetime) -> bool:
    """Say whether a quote was made before it was received, and not long before."""
    return timedelta(0) <= received - quote.at <= FRESH


class Market(Protocol):
    def volatility(self, day: date) -> float: ...
    def spot(self) -> float: ...
    def puts(self, expiry: datetime) -> list[Put]: ...
    def quote(self, name: str) -> Quote: ...
    def delivery(self, day: date) -> float | None: ...


def _get(method: str, query: dict[str, str]) -> object:
    """Ask one fixed host. A redirect, an error or a long answer is refused."""
    path = f"/api/v2/public/{method}?{urlencode(query, quote_via=quote)}"
    context = ssl.create_default_context()
    try:
        with closing(
            http.client.HTTPSConnection(HOST, timeout=15, context=context)
        ) as web:
            web.request("GET", path, headers={"User-Agent": "signal-foundry"})
            reply = web.getresponse()
            body = reply.read(MAX_EVIDENCE_BYTES + 1)
    except (OSError, http.client.HTTPException) as exc:
        raise Unusable("The option venue did not answer") from exc
    if reply.status != 200:
        raise Unusable("The option venue refused the question")
    try:
        answer = decode(body, MAX_EVIDENCE_BYTES)
    except FoundryError as exc:
        raise Unusable("The option venue's answer cannot be read") from exc
    if not isinstance(answer, dict) or answer.get("testnet") is not False:
        raise Unusable("The option venue's answer is not from its real market")
    if "error" in answer or "result" not in answer:
        raise Unusable("The option venue reported an error")
    return answer.get("result")


def _number(value: object, *, zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise Unusable("A number is missing")
    try:
        found = float(value)
    except OverflowError as exc:
        raise Unusable("A number cannot be right") from exc
    if not math.isfinite(found) or found < 0 or (found == 0 and not zero):
        raise Unusable("A number cannot be right")
    return found


def _table(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise Unusable("An answer has the wrong shape")
    return value


def _rows(value: object) -> list[Any]:
    if not isinstance(value, list):
        raise Unusable("An answer has the wrong shape")
    return value


def _moment(value: object) -> datetime:
    try:
        return datetime.fromtimestamp(_number(value) / 1000, UTC)
    except (OverflowError, ValueError, OSError) as exc:
        raise Unusable("A time cannot be right") from exc


def _best(value: object) -> tuple[float, float] | None:
    """The first price and size of one side, or None if that side is empty."""
    rows = _rows(value)
    if not rows:
        return None
    best = _rows(rows[0])
    if len(best) != 2:
        raise Unusable("A price has the wrong shape")
    return _number(best[0]), _number(best[1])


class Deribit:
    """Dollar-settled Bitcoin puts. ``get`` is replaced in tests."""

    def __init__(self, get: Get = _get) -> None:
        self._get = get

    def volatility(self, day: date) -> float:
        """The volatility index at the close of a day that is over, as a fraction."""
        start = datetime(day.year, day.month, day.day, tzinfo=UTC)
        edge = str(int(start.timestamp() * 1000))
        query = {"currency": "BTC", "resolution": "1D"}
        query |= {"start_timestamp": edge, "end_timestamp": edge}
        rows = _rows(_table(self._get("get_volatility_index_data", query)).get("data"))
        found = [x for x in map(_rows, rows) if x and x[0] == int(edge)]
        if len(found) != 1 or len(found[0]) != 5:
            raise Unusable("The volatility index has no single value for that day")
        level = _number(found[0][4]) / 100
        if level > 5:
            raise Unusable("The volatility index cannot be right")
        return level

    def spot(self) -> float:
        answer = _table(self._get("get_index_price", {"index_name": "btc_usdc"}))
        return _number(answer.get("index_price"))

    def puts(self, expiry: datetime) -> list[Put]:
        """Every put listed now for this delivery time."""
        query = {"currency": "USDC", "kind": "option", "expired": "false"}
        found: dict[str, Put] = {}
        for row in map(_table, _rows(self._get("get_instruments", query))):
            name = row.get("instrument_name")
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                continue
            if row.get("state") != "open" or row.get("is_active") is not True:
                continue  # Listed, but halted, locked or settling. Nothing to sell.
            put = self._contract(name, row)
            if name in found:
                raise Unusable("The venue listed a contract twice")
            found[name] = put
        return [put for put in found.values() if put.expiry == expiry]

    @staticmethod
    def _contract(name: str, row: dict[str, Any]) -> Put:
        """Check that a contract's terms, name, strike and delivery time agree."""
        try:
            put = listed(name)
        except ValueError as exc:
            raise Unusable("A contract has an impossible name") from exc
        numbers = {"contract_size": 1, "min_trade_amount": LOT}
        numbers |= {"taker_commission": SALE_FEE, "strike": put.strike}
        if any(_number(row.get(key)) != x for key, x in numbers.items()) or any(
            row.get(key) != x for key, x in _TERMS.items()
        ):
            raise Unusable("The venue changed the terms of its contracts")
        if _moment(row.get("expiration_timestamp")) != put.expiry:
            raise Unusable("A contract's name and delivery time differ")
        created = _moment(row.get("creation_timestamp"))
        if created >= put.expiry:
            raise Unusable("A contract was listed after its delivery")
        return replace(put, created=created)

    def quote(self, name: str) -> Quote:
        strike = listed(name).strike
        query = {"instrument_name": name, "depth": "1"}
        row = _table(self._get("get_order_book", query))
        if row.get("instrument_name") != name or row.get("state") != "open":
            raise Unusable("The quote is for something else, or trading stopped")
        bid, ask = _best(row.get("bids")), _best(row.get("asks"))
        mark = _number(row.get("mark_price"), zero=True)
        told = (row.get("best_bid_price"), row.get("best_bid_amount"))
        if bid and any(
            x is not None and _number(x) != y for x, y in zip(told, bid, strict=True)
        ):
            raise Unusable("The quote contradicts itself")
        if bid and ask and ask[0] < bid[0]:
            raise Unusable("The quote is crossed")
        if mark > strike or (bid and bid[0] >= strike):
            raise Unusable("A put cannot be worth more than its strike")
        return Quote(
            name=name,
            at=_moment(row.get("timestamp")),
            spot=_number(row.get("index_price")),
            mark=mark,
            bid=bid[0] if bid else None,
            size=bid[1] if bid else 0.0,
        )

    def delivery(self, day: date) -> float | None:
        """The official price contracts settled at, or None if it is not out yet."""
        query = {"index_name": "btc_usdc", "offset": "0", "count": "1000"}
        answer = _table(self._get("get_delivery_prices", query))
        rows = [_table(x) for x in _rows(answer.get("data"))]
        found = [x.get("delivery_price") for x in rows if x.get("date") == str(day)]
        if len(found) > 1:
            raise Unusable("A day has two delivery prices")
        return _number(found[0]) if found else None
