"""Narrow Alpaca paper spot adapter. No entry point or implicit connection.

The bounded worker owns the account binding, journal, clock, independent stop,
risk checks and kill deadline. Reads are observations, never trade permissions.
All quantities are in the base asset, prices and cash in USD. Never infer a
net position from gross fills. Do not log these private objects or responses.
"""

from __future__ import annotations

import http.client
import json
import re
import ssl
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Context, Decimal, localcontext
from email.utils import format_datetime, parsedate_to_datetime
from hashlib import sha256
from threading import Lock
from types import MappingProxyType
from typing import Literal, Protocol, cast
from urllib.parse import urlencode

from signal_foundry.boundary import decode, encode
from signal_foundry.trading import alpaca
from signal_foundry.trading.control.host import MAX_CLOCK_ERROR
from signal_foundry.trading.crypto_book import (
    QUOTE_AGE,
    Broker,
    Coin,
    Fill,
    Order,
    Unavailable,
    Uncertain,
    View,
)

Claim = Callable[[], None]
Read = Literal["account", "positions", "orders", "assets", "quotes", "find"]
_PAIR = re.compile(r"[A-Z][A-Z0-9]{1,11}/USD")
_ID = re.compile(r"[a-zA-Z0-9_:-]{1,48}")
_UUID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")
_ZERO = Decimal(0)
_MAX_PAIRS = 10
_MAX_OPEN = 100
_MAX_BODY = 4 << 20
_WORKING = {"accepted", "pending_new", "new", "partially_filled", "pending_cancel"}
_TERMINAL = {"filled", "canceled", "expired", "rejected"}


def _require(condition: bool) -> None:
    if not condition:
        raise Unavailable("crypto_contract")


def _pair(value: object) -> str:
    if type(value) is not str or not _PAIR.fullmatch(value) or value == "USD/USD":
        raise Unavailable("crypto_pair")
    return value


def _client(value: object) -> str:
    if type(value) is not str or not _ID.fullmatch(value):
        raise Unavailable("crypto_id")
    return value


def _broker(value: object) -> str:
    if type(value) is not str or not _UUID.fullmatch(value):
        raise Unavailable("crypto_broker_id")
    return value


def _num(value: object, *, zero: bool = False, scale: int = 22) -> Decimal:
    """Accept bounded unsigned decimal text or a lossless JSON number."""
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,18}(?:\.[0-9]{1,22})?", value):
        amount = Decimal(value)
    elif type(value) is int or type(value) is Decimal:
        amount = Decimal(value)
    else:
        raise Unavailable("crypto_number")
    exponent = amount.as_tuple().exponent
    _require(
        amount.is_finite()
        and not amount.is_signed()
        and isinstance(exponent, int)
        and -scale <= exponent <= 17
        and amount.adjusted() < 18
        and (zero or amount > 0)
    )
    return amount


def _order(order: Order) -> None:
    """Validate the immutable book record again at the wire boundary."""
    _require(type(order) is Order)
    _client(order.client)
    _pair(order.pair)
    _require(type(order.side) is str and order.side in ("buy", "sell"))
    _require(type(order.quantity) is Decimal and type(order.limit) is Decimal)
    with localcontext(Context(prec=96)):
        _require(_num(order.quantity, scale=9) * _num(order.limit, scale=9) <= 200_000)


@dataclass(frozen=True, slots=True, repr=False)
class Receipt:
    """One bounded JSON result and the timestamp on its HTTPS response."""

    at: datetime
    data: object


class Transport(Protocol):
    """Closed operations, no caller-controlled URL, auth, method or wire body."""

    def read(self, kind: Read, names: tuple[str, ...] = ()) -> Receipt: ...
    def post(self, order: Order, claim: Claim) -> Receipt: ...
    def delete(self, broker_id: str) -> None: ...


def _roster(pairs: Sequence[str]) -> tuple[str, ...]:
    _require(type(pairs) in (list, tuple) and 1 <= len(pairs) <= _MAX_PAIRS)
    result = tuple(_pair(p) for p in pairs)
    _require(len(set(result)) == len(result))
    return result


def _row(raw: object) -> dict[str, object]:
    if type(raw) is not dict:
        raise Unavailable("crypto_object")
    return cast(dict[str, object], raw)


def _rows(raw: object, maximum: int) -> list[dict[str, object]]:
    if type(raw) is not list or len(raw) > maximum:
        raise Unavailable("crypto_rows")
    return [_row(item) for item in raw]


def _symbol(row: dict[str, object]) -> str:
    value = row.get("symbol")
    if type(value) is not str or not re.fullmatch(r"[A-Z0-9./_-]{1,48}", value):
        raise Unavailable("crypto_symbol")
    if (
        row.get("asset_class") == "crypto"
        and "/" not in value
        and value.endswith("USD")
    ):
        return value[:-3] + "/USD"
    return value


def _fill(row: dict[str, object]) -> Fill:
    """Reject other order types, replacements, broken totals and price violations."""
    side = row.get("side")
    state = row.get("status")
    if (
        row.get("asset_class") != "crypto"
        or row.get("type") != "limit"
        or row.get("order_type", "limit") != "limit"
        or row.get("time_in_force") != "ioc"
        or row.get("order_class", "simple") not in ("simple", "")
        or row.get("extended_hours", False) is not False
        or row.get("legs") not in (None, [])
        or any(
            row.get(k) is not None
            for k in (
                "notional",
                "stop_price",
                "trail_price",
                "trail_percent",
                "replaces",
                "replaced_by",
                "group_id",
                "group_role",
            )
        )
        or side not in ("buy", "sell")
        or type(state) is not str
        or state not in _WORKING | _TERMINAL
    ):
        raise Unavailable("crypto_order")
    order = Order(
        _client(row.get("client_order_id")),
        _symbol(row),
        side,
        _num(row.get("qty")),
        _num(row.get("limit_price")),
    )
    _order(order)
    filled = _num(row.get("filled_qty"), zero=True)
    _require(
        filled <= order.quantity and (state == "filled") == (filled == order.quantity)
    )
    _require(state != "partially_filled" or filled > 0)
    _require(
        not filled
        or state
        in {"partially_filled", "pending_cancel", "filled", "canceled", "expired"}
    )
    price = row.get("filled_avg_price")
    _require((price is None) == (filled == 0))
    average = None if price is None else _num(price)
    if average is not None:
        _require(average <= order.limit if side == "buy" else average >= order.limit)
    return Fill(
        order, state in _TERMINAL, filled, average or _ZERO, _broker(row.get("id"))
    )


def _now() -> datetime:
    return datetime.now(UTC)


def _quoted(raw: object, now: datetime) -> datetime:
    if type(raw) is str and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(?:\.[0-9]{1,9})?(?:Z|\+00:00)",
        raw,
    ):
        try:
            stamp = datetime.fromisoformat(raw)
        except ValueError:
            pass
        else:
            if -timedelta(seconds=1) < now - stamp < QUOTE_AGE:
                return stamp
    raise Unavailable("crypto_quote")


def _account(row: dict[str, object]) -> tuple[str, Decimal, bool, Decimal]:
    identity = row.get("id")
    _require(row.get("currency") == "USD")
    if not isinstance(identity, str) or not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,128}", identity
    ):
        raise Unavailable("crypto_account")
    flags = tuple(
        row.get(k)
        for k in ("trading_blocked", "account_blocked", "trade_suspended_by_user")
    )
    _require(all(type(flag) is bool for flag in flags))
    power = _num(row.get("non_marginable_buying_power"), zero=True)
    blocked = (
        row.get("status") != "ACTIVE"
        or row.get("crypto_status") != "ACTIVE"
        or any(flags)
    )
    return (
        sha256(identity.encode()).hexdigest(),
        _num(row.get("cash"), zero=True),
        blocked,
        power,
    )


def _holdings(
    raw: object, names: tuple[str, ...], foreign: list[str]
) -> dict[str, tuple[Decimal, Decimal]]:
    result = {}
    for position in _rows(raw, 100):
        name = _symbol(position)
        if (
            name not in names
            or position.get("asset_class") != "crypto"
            or position.get("side") != "long"
        ):
            foreign.append(name)
            continue
        held = _num(position.get("qty"))
        available = _num(position.get("qty_available"), zero=True)
        _require(name not in result and available <= held)
        result[name] = held, available
    return result


def _pending(
    raw: object, names: tuple[str, ...], foreign: list[str]
) -> tuple[tuple[str, ...], tuple[Fill, ...]]:
    seen: set[str] = set()
    ids: set[str] = set()
    clients = []
    reports = []
    for row in _rows(raw, _MAX_OPEN):
        name = _symbol(row)
        client = _client(row.get("client_order_id"))
        identity = _broker(row.get("id"))
        _require(client not in seen and identity not in ids)
        clients.append(client)
        seen.add(client)
        ids.add(identity)
        try:
            status = row.get("status")
            _require(name in names and isinstance(status, str) and status in _WORKING)
            reports.append(_fill(row))
        except Unavailable:
            # The runner must freeze on unsupported activity, including a
            # known name attached to a different or malformed order type.
            foreign.append(name)
    return tuple(clients), tuple(reports)


def _assets(raw: object, names: tuple[str, ...]) -> dict[str, dict[str, object]]:
    """Validate the roster, then retain size metadata only for eligible pairs."""
    selected = {}
    for row in _rows(raw, 1024):
        name = _symbol(row)
        if name in names:
            _require(
                name not in selected
                and row.get("class") == "crypto"
                and row.get("status") in ("active", "inactive")
            )
            if row["status"] == "active":
                _require(type(row.get("tradable")) is bool)
                if row["tradable"]:
                    _require(
                        row.get("fractionable") is True
                        and row.get("marginable") is False
                        and row.get("shortable") is False
                    )
            selected[name] = row
    return {
        name: row
        for name, row in selected.items()
        if row["status"] == "active" and row["tradable"] is True
    }


def _two_sided(
    name: str, raw: object, now: datetime, tick: Decimal
) -> tuple[Decimal, Decimal, datetime]:
    q = _row(raw)
    _require(all(type(q.get(k)) in (int, Decimal) for k in ("bp", "ap", "bs", "as")))
    bid = _num(q.get("bp"))
    ask = _num(q.get("ap"))
    _num(q.get("bs"))
    _num(q.get("as"))
    _require(bid <= ask and q.get("S", name) == name)
    with localcontext(Context(prec=96)):
        _require(bid % tick == ask % tick == 0)
    return bid, ask, _quoted(q.get("t"), now)


def _coin(
    name: str,
    position: tuple[Decimal, Decimal],
    asset: dict[str, object] | None,
    raw: object,
    now: datetime,
) -> Coin:
    """Preserve inventory despite quote loss. Never invent a price or lot size."""
    if asset is None:
        # Unavailable size metadata is explicitly zero only on a disabled
        # pair with no price. Nothing may round a quantity or claim it is flat.
        return Coin(name, *position, None, None, None, False, _ZERO, _ZERO, _ZERO)
    tick = _num(asset.get("price_increment"), scale=9)
    try:
        prices: tuple[Decimal | None, Decimal | None, datetime | None] = _two_sided(
            name, raw, now, tick
        )
    except Unavailable:
        # Never let a bad book on one pair hide a pending order on another.
        prices = (None, None, None)
    bid, ask, stamp = prices
    return Coin(
        name,
        *position,
        bid,
        ask,
        stamp,
        True,
        _num(asset.get("min_order_size"), scale=9),
        _num(asset.get("min_trade_increment"), scale=9),
        tick,
    )


class PaperCrypto(Broker):
    """Normalize a bounded paper transport. No discovery, polling or retries."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    def view(self, pairs: tuple[str, ...]) -> View:
        """Read the complete account and report external holdings and orders.

        The last response supplies UTC time. The caller still rechecks time,
        balances, identity, working orders and exact ledger policy at claim.
        This is a sequence of observations, never an atomic account snapshot.
        """
        names = _roster(pairs)
        read = self._transport.read
        first = read("account")
        account, cash, blocked, power = _account(_row(first.data))
        foreign: list[str] = []
        holdings = _holdings(read("positions").data, names, foreign)
        pending, reports = _pending(read("orders").data, names, foreign)
        result = read("assets")
        assets = _assets(result.data, names)
        # Keep a delisted name out of the batch entirely. A provider may
        # reject the whole query for one invalid symbol. Never infer a price
        # from unsolicited quotes for inactive members of the original roster.
        eligible = tuple(name for name in names if name in assets)
        quotes: dict[str, object] = {}
        if eligible:
            result = read("quotes", eligible)
            quotes = _row(_row(result.data).get("quotes"))
            _require(quotes.keys() <= set(names))
        _require(timedelta() <= result.at - first.at <= timedelta(seconds=_LIFETIME))
        coins = {
            name: _coin(
                name,
                holdings.get(name, (_ZERO, _ZERO)),
                assets.get(name),
                quotes.get(name),
                result.at,
            )
            for name in names
        }
        return View(
            account,
            result.at,
            cash,
            blocked,
            MappingProxyType(coins),
            pending,
            tuple(foreign),
            power,
            reports,
        )

    def find(self, client: str) -> Fill | None:
        """Only lookup 404 with the missing-order code can return None."""
        raw = self._transport.read("find", (_client(client),)).data
        if raw is None:
            return None
        fill = _fill(_row(raw))
        _require(fill.order.client == client)
        return fill

    def submit(self, order: Order, claim: Claim) -> Fill:
        """Verify the echo but require a separate lookup and balance check."""
        _order(order)
        _require(callable(claim))
        reply = self._transport.post(order, claim)
        try:
            report = _fill(_row(reply.data))
            _require(report.order == order)
        except Unavailable:
            raise Uncertain("crypto_echo") from None
        return report

    def cancel(self, broker_id: str) -> None:
        """An accepted cancellation still requires a fresh order lookup."""
        self._transport.delete(_broker(broker_id))


# Only these HTTPS targets exist. A fresh worker owns one short transport.
_PAPER = "paper-api.alpaca.markets"
_DATA = "data.alpaca.markets"
_ACTIONS = "/v2/orders"
_READS = {
    "account": "/v2/account",
    "positions": "/v2/positions",
    "orders": _ACTIONS + "?status=open&limit=101&nested=false",
    "assets": "/v2/assets?asset_class=crypto",
}
_TIMEOUT = 5.0
_LIFETIME = 25.0
_WRITE_WINDOW = 15.0


def _target(kind: Read, names: tuple[str, ...]) -> str:
    if kind == "quotes":
        query = urlencode({"symbols": ",".join(_roster(names))})
        return "/v1beta3/crypto/us/latest/quotes?" + query
    if kind == "find":
        _require(len(names) == 1)
        return (
            _ACTIONS
            + ":by_client_order_id?"
            + urlencode({"client_order_id": _client(names[0])})
        )
    _require(kind in _READS and names == ())
    return _READS[kind]


def _body(order: Order) -> bytes:
    _require(type(order) is Order)
    _order(order)
    return encode(
        {
            "client_order_id": order.client,
            "symbol": order.pair,
            "side": order.side,
            "qty": format(order.quantity, "f"),
            "type": "limit",
            "time_in_force": "ioc",
            "limit_price": format(order.limit, "f"),
        },
        2048,
    )


def _budget(end: float) -> float:
    left = end - time.monotonic()
    if left <= 0:
        raise Unavailable("crypto_timeout")
    return min(_TIMEOUT, left)


def _response(response: http.client.HTTPResponse, deadline: float) -> object:
    """Reject compressed, ambiguous, incomplete and excessive responses."""
    kind = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
    length = response.getheader("Content-Length")
    transfer = response.getheader("Transfer-Encoding")
    _require(
        kind == "application/json"
        and response.getheader("Content-Encoding", "identity") == "identity"
        and (transfer is None or (transfer == "chunked" and length is None))
    )
    if length is not None:
        _require(
            re.fullmatch(r"[0-9]{1,8}", length) is not None
            and 0 < int(length) <= _MAX_BODY
        )
    body = bytearray()
    while True:
        _budget(deadline)
        chunk = response.read1(min(65536, _MAX_BODY + 1 - len(body)))
        _budget(deadline)
        if not chunk:
            break
        body.extend(chunk)
        _require(len(body) <= _MAX_BODY)
    _require(length is None or len(body) == int(length))
    payload = bytes(body)
    # First apply the common duplicate-key, finite and structural limits.
    # Then decode the same immutable bytes with exact base-ten JSON fractions.
    decode(payload, _MAX_BODY)
    raw = json.loads(payload.decode("utf-8"), parse_float=Decimal)
    _require(type(raw) in (list, dict))
    return raw


def _provider_time(reply: http.client.HTTPResponse) -> datetime:
    """Require exactly one IMF-fixdate from the provider, close to this clock."""
    raw = reply.getheader("Date")
    _require(isinstance(raw, str) and len(raw) == 29)
    try:
        stamp = parsedate_to_datetime(str(raw))
    except (ValueError, OverflowError):
        raise Unavailable("crypto_clock") from None
    _require(stamp.tzinfo is not None and stamp.utcoffset() == timedelta())
    stamp = stamp.astimezone(UTC)
    _require(
        format_datetime(stamp, usegmt=True) == raw
        and abs(stamp - _now()) <= MAX_CLOCK_ERROR
    )
    return stamp


def _receive(reply: http.client.HTTPResponse, kind: str, end: float) -> Receipt:
    """Only the documented missing order can be represented by an empty lookup."""
    _budget(end)
    data: object = None
    if kind == "find" and reply.status == 404:
        missing = _row(_response(reply, end))
        code = missing.get("code")
        _require(
            type(code) is int
            and code == 40410000
            and missing.keys() <= {"code", "message"}
            and isinstance(missing.get("message", ""), str)
        )
    elif kind == "cancel" and reply.status == 204:
        _require(
            reply.getheader("Transfer-Encoding") is None
            and reply.getheader("Content-Length") in (None, "0")
        )
    elif kind == "cancel" or reply.status != 200:
        raise Unavailable("crypto_provider")
    else:
        data = _response(reply, end)
    _budget(end)
    return Receipt(_provider_time(reply), data)


class HTTPS:
    """Single bounded paper worker, GET only unless bound to one exact write.

    Construct only inside an authorized worker with a 30-second parent timeout.
    reserve durably debits the shared provider quota before every request.
    For submission, pass the saved intent, independent stop reader and a claim
    that commits that same intent and checks account, freshness, limits and stop.
    For cancellation, bind a separate worker to an owned ID and durable claim.
    Claims must return None on success and raise on refusal. No worker retries.
    """

    def __init__(
        self,
        reserve: Claim,
        *,
        intent: Order | None = None,
        stopped: Callable[[], bool] | None = None,
        cancel_id: str | None = None,
        cancel_claim: Claim | None = None,
        keys: alpaca.Credentials | None = None,
    ) -> None:
        _require(callable(reserve))
        _require(intent is None or cancel_id is None)
        _require((intent is not None) == (stopped is not None))
        _require((cancel_id is not None) == (cancel_claim is not None))
        _require(stopped is None or callable(stopped))
        _require(cancel_claim is None or callable(cancel_claim))
        self._lock = Lock()
        self._reserve = reserve
        self._intent = None if intent is None else _body(intent)
        self._stop = stopped
        self._cancel = None if cancel_id is None else _broker(cancel_id)
        self._cancel_claim = cancel_claim
        self._remaining = 1 if intent or cancel_id else 32
        self._start = time.monotonic()
        self._opened = _now() if intent or cancel_id else None
        self._checked = self._opened
        self._purchase = intent is not None and intent.side == "buy"
        # One process passes the same keys each time, so its account cannot change.
        self._keys = keys

    def _admission(self, expiry: float) -> float:
        """Reject a clock step or UTC purchase rollover before a write.

        Sleep can advance UTC without a comparable monotonic interval. Check
        both clocks after TLS and again after the durable claim and stop read.
        The caller also checks its own narrower intent and quote expiries.
        """
        left = _budget(expiry)
        if self._opened is None:
            return left
        now = _now()
        age = (now - self._opened).total_seconds()
        elapsed = time.monotonic() - self._start
        if (
            self._checked is None
            or now < self._checked
            or not 0 <= elapsed < _WRITE_WINDOW
            or age >= _WRITE_WINDOW
            or abs(age - elapsed) > MAX_CLOCK_ERROR.total_seconds()
            or (self._purchase and now.date() != self._opened.date())
        ):
            raise Unavailable("crypto_write_clock")
        self._checked = now
        return min(left, _WRITE_WINDOW - max(age, elapsed))

    def read(self, kind: Read, names: tuple[str, ...] = ()) -> Receipt:
        """Read one exact operation. Only lookup supports a missing result."""
        _require(self._intent is None and self._cancel is None)
        _require(type(kind) is str and kind in (*_READS, "find", "quotes"))
        return self._exchange(kind, names)

    def post(self, order: Order, claim: Claim) -> Receipt:
        """Only a matching, still fresh, durably claimed IOC can be sent."""
        _require(self._intent == _body(order) and callable(claim))
        return self._exchange("submit", (), claim)

    def delete(self, broker_id: str) -> None:
        """Request cancellation of a single previously identified paper order."""
        _require(self._cancel == _broker(broker_id))
        self._exchange("cancel", (), self._cancel_claim)

    @staticmethod
    def _commit(callback: Callable[[], object]) -> None:
        if callback() is not None:
            raise Unavailable("crypto_claim")

    def _exchange(
        self,
        kind: Read | Literal["submit", "cancel"],
        names: tuple[str, ...],
        claim: Claim | None = None,
    ) -> Receipt:
        method = "GET"
        if kind == "submit":
            _require(self._intent is not None and self._stop is not None)
            method, target = "POST", _ACTIONS
        elif kind == "cancel":
            method, target = "DELETE", _ACTIONS + "/" + _broker(self._cancel)
            _require(claim is self._cancel_claim)
        else:
            _require(self._intent is None and self._cancel is None)
            target = _target(kind, names)
        writing = method != "GET"
        _require(writing == callable(claim))
        with self._lock:
            if self._remaining <= 0:
                raise Unavailable("crypto_budget")
            self._remaining -= 1
        end = self._start + _LIFETIME
        expiry = self._start + (_WRITE_WINDOW if writing else _LIFETIME)
        self._admission(expiry)
        try:
            self._commit(self._reserve)
            if self._keys is None:
                self._keys = alpaca.credentials()
        except Exception:
            # A local storage or key-provider failure must not expose diagnostics.
            raise Unavailable("crypto_admission") from None
        headers = {
            "APCA-API-KEY-ID": self._keys.key,
            "APCA-API-SECRET-KEY": self._keys.secret,
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "Content-Type": "application/json",
            "Connection": "close",
        }
        claimed = False
        body = self._intent
        try:
            context = ssl.create_default_context()
            _require(
                context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
            )
            connection = http.client.HTTPSConnection(
                _DATA if kind == "quotes" else _PAPER,
                timeout=self._admission(expiry),
                context=context,
            )
            try:
                connection.auto_open = 0
                connection.connect()
                self._admission(expiry)
                _require(connection.sock is not None)
                if claim is not None:
                    self._commit(claim)
                    claimed = True
                    if self._stop is not None and self._stop() is not False:
                        raise Unavailable("paper_disabled")
                if connection.sock is None:
                    raise Unavailable("crypto_connection")
                connection.sock.settimeout(self._admission(expiry))
                connection.request(method, target, body=body, headers=headers)
                _budget(end)
                with connection.getresponse() as reply:
                    return _receive(reply, kind, end)
            finally:
                connection.close()
        except Exception as exc:
            # Include a failed stop read or cleanup after a committed claim.
            # No post-claim exception can be reported as a safe retry.
            if claimed:
                raise Uncertain("crypto_uncertain") from None
            if isinstance(exc, Unavailable):
                raise
            raise Unavailable("crypto_transport") from None
