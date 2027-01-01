"""In-memory HTTP peer for the disabled crypto paper adapter. No network."""

from __future__ import annotations

import http.client
import json
import ssl
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import pytest

from signal_foundry.trading import crypto_broker as b

NOW = datetime(2026, 1, 4, 23, 59, 59, tzinfo=UTC)
PAIR = "ABC/USD"
BUY = b.Order("demo-1", PAIR, "buy", D("0.013"), D("10.25"))
BID = "00000000-0000-4000-8000-000000000001"
SECOND = "00000000-0000-4000-8000-000000000002"
LOOKUP = "/v2/orders:by_client_order_id?client_order_id=demo-1"
PAPER = "paper-api.alpaca.markets"
DATA = "data.alpaca.markets"
LIMITS = "/v2/assets?asset_class=crypto"
RESTING = "/v2/orders?status=open&limit=101&nested=false"
TOP = "/v1beta3/crypto/us/latest/quotes?symbols=ABC%2FUSD"


def accepted(**changes):
    return (
        dict(
            id=BID,
            client_order_id=BUY.client,
            symbol="ABCUSD",
            qty="0.013",
            limit_price="10.25",
            side="buy",
            asset_class="crypto",
            type="limit",
            time_in_force="ioc",
            order_class="simple",
            filled_qty="0",
            filled_avg_price=None,
            status="new",
        )
        | changes
    )


def asset(name=PAIR, **changes):
    return {
        "class": "crypto",
        "symbol": name,
        "status": "active",
        "tradable": True,
        "fractionable": True,
        "shortable": False,
        "marginable": False,
        "min_order_size": "0.001",
        "min_trade_increment": "0.0001",
        "price_increment": "0.01",
    } | changes


def quote(**changes):
    return (
        dict(
            t="2026-01-04T23:59:58.999999999Z", bp=10, ap=10.25, bs=1.2, **{"as": 0.25}
        )
        | changes
    )


def position(**changes):
    return (
        dict(
            symbol="ABCUSD",
            asset_class="crypto",
            qty="0.0129675",
            qty_available="0.0129675",
            side="long",
        )
        | changes
    )


def account(**changes):
    return (
        dict(
            id="fictional",
            currency="USD",
            status="ACTIVE",
            crypto_status="ACTIVE",
            cash="499.86675",
            non_marginable_buying_power="499.86",
            trade_suspended_by_user=False,
            trading_blocked=False,
            account_blocked=False,
        )
        | changes
    )


def view_rows():
    return [account(), [position()], [], [asset()], {"quotes": {PAIR: quote()}}]


def packet(raw, status=200, extra="", length=True):
    body = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
    size = f"Content-Length: {len(body)}\r\n" if length else ""
    return (
        f"HTTP/1.1 {status} Demo\r\nDate: Sun, 04 Jan 2026 23:59:59 GMT\r\n"
        "Content-Type: application/json\r\n"
        f"{size}{extra}Connection: close\r\n\r\n"
    ).encode() + body


class Memory:
    """A TLS stand-in only. The real stdlib still serializes and parses HTTP."""

    def __init__(self, server, host):
        self.server = server
        self.host = host
        self.wire = bytearray()
        server.wires.append(self)

    def sendall(self, data):
        self.server.events.append("send")
        if self.server.fail == "send":
            raise OSError("private")
        self.wire.extend(data)

    def settimeout(self, value):
        assert 0 < value <= 5

    def makefile(self, mode):
        assert mode == "rb"
        self.server.events.append("response")
        if self.server.fail == "reply":
            return BytesIO(b"")
        return BytesIO(self.server.packets.pop(0))

    def close(self):
        self.server.events.append("close")

    def request(self):
        head, body = bytes(self.wire).split(b"\r\n\r\n")
        line, *headers = head.decode("ascii").split("\r\n")
        assert f"Host: {self.host}" in headers
        assert "APCA-API-KEY-ID: InventedKey" in headers
        assert "APCA-API-SECRET-KEY: InventedSecret" in headers
        assert "Accept-Encoding: identity" in headers
        assert "Invented" not in line
        return self.host, line, body


class Peer:
    def __init__(self):
        self.packets = []
        self.wires = []
        self.events = []
        self.fail = ""
        self.elapsed = 0.0

    def add(self, *values):
        self.packets.extend(packet(value) for value in values)

    def keys(self):
        self.events.append("worker")
        return b.alpaca.Credentials("InventedKey", "InventedSecret")

    def reserve(self):
        self.events.append("quota")

    def claim(self):
        self.events.append("claim")

    def stopped(self):
        self.events.append("stop")
        return self.fail == "stopped"

    def api(self, **kwargs):
        return b.PaperCrypto(b.HTTPS(self.reserve, **kwargs))

    def writer(self, order=BUY):
        return self.api(intent=order, stopped=self.stopped)

    def cancel(self):
        return self.api(cancel_id=BID, cancel_claim=self.claim)

    def view(self, values):
        self.add(*values)
        return self.api().view([PAIR])


@pytest.fixture
def peer(monkeypatch):
    peer = Peer()

    class FakeTLS(http.client.HTTPSConnection):
        def connect(self):
            peer.events.append("tls")
            assert self.port == 443 and self.host in {PAPER, DATA}
            assert self.auto_open == 0 and 0 < self.timeout <= 5
            assert self._context.check_hostname
            assert self._context.verify_mode == ssl.CERT_REQUIRED
            if peer.fail == "connect":
                raise ssl.SSLError("private")
            self.sock = Memory(peer, self.host)
            self.sock.owner = self

    monkeypatch.setattr(b.http.client.HTTPSConnection, "connect", FakeTLS.connect)
    monkeypatch.setattr(
        b.ssl, "create_default_context", lambda: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    )
    monkeypatch.setattr(b.alpaca, "credentials", peer.keys)
    monkeypatch.setattr(b, "time", SimpleNamespace(monotonic=lambda: peer.elapsed))
    monkeypatch.setattr(b, "_now", lambda: NOW)
    return peer


def test_view_complete_routes_fee_dust_and_order_ledger(peer):
    rows = view_rows()
    rows[2] = [
        accepted(status="partially_filled", filled_qty="0.002", filled_avg_price="10")
    ]
    rows[3].append(asset("ZZZ/BTC"))
    view = peer.view(rows)
    assert view.account == sha256(b"fictional").hexdigest() and view.at == NOW
    assert view.cash == D("499.86675") and view.blocked is False
    assert view.foreign == ()
    coin = view.coins[PAIR]
    assert coin == b.Coin(
        PAIR,
        D("0.0129675"),
        D("0.0129675"),
        D("10"),
        D("10.25"),
        NOW - timedelta(microseconds=1),
        True,
        D("0.001"),
        D("0.0001"),
        D("0.01"),
    )
    assert coin.quantity == BUY.quantity * (1 - D("0.0025"))
    assert coin.available % coin.increment == D("0.0000675")
    assert view.working == ("demo-1",)
    assert [w.request() for w in peer.wires] == [
        (DATA if target == TOP else PAPER, f"GET {target} HTTP/1.1", b"")
        for target in ["/v2/account", "/v2/positions", RESTING, LIMITS, TOP]
    ]
    assert peer.events.count("quota") == 5 and peer.events.count("worker") == 1
    assert peer.events.count("tls") == 5 and peer.events.count("close") == 5
    assert "fictional" not in repr(view)
    with pytest.raises(TypeError):
        view.coins["XXX/USD"] = coin
    with pytest.raises(FrozenInstanceError):
        coin.available = D(5)


def test_exact_ioc_after_claim_and_check_before_wire(peer):
    peer.add(accepted())
    api = peer.writer()
    assert not peer.events
    assert api.submit(BUY, peer.claim).order == BUY
    assert peer.events == [
        "quota",
        "worker",
        "tls",
        "claim",
        "stop",
        "send",
        "send",
        "response",
        "close",
    ]
    host, line, body = peer.wires[0].request()
    assert (host, line) == (PAPER, "POST /v2/orders HTTP/1.1")
    assert json.loads(body) == {
        "client_order_id": "demo-1",
        "side": "buy",
        "symbol": "ABC/USD",
        "qty": "0.013",
        "type": "limit",
        "limit_price": "10.25",
        "time_in_force": "ioc",
    }
    with pytest.raises(b.Unavailable, match="crypto_budget"):
        api.submit(BUY, peer.claim)
    assert len(peer.wires) == 1


def test_lookup_partial_cancel_and_acknowledgement_are_distinct(peer):
    peer.packets.append(packet(b"", 204))
    peer.cancel().cancel(BID)
    assert peer.events == [
        "quota",
        "worker",
        "tls",
        "claim",
        "send",
        "response",
        "close",
    ]
    assert peer.wires[0].request() == (PAPER, f"DELETE /v2/orders/{BID} HTTP/1.1", b"")
    peer.add(accepted(status="canceled", filled_qty="0.005", filled_avg_price="10.23"))
    fill = peer.api().find("demo-1")
    assert peer.wires[1].request() == (PAPER, f"GET {LOOKUP} HTTP/1.1", b"")
    assert fill == b.Fill(BUY, True, D("0.005"), D("10.23"), BID)


def test_only_lookup_404_is_absence(peer):
    peer.packets.extend(
        [packet({"code": 40410000}, 404), packet({"code": 40410000}, 404)]
    )
    assert peer.api().find("demo-1") is None
    with pytest.raises(b.Unavailable, match="crypto_provider"):
        peer.api().view([PAIR])
    assert peer.events.count("claim") == 0 and len(peer.wires) == 2


def test_partial_fill_then_lost_post_never_retries(peer):
    partial = accepted(
        status="partially_filled", filled_qty="0.003", filled_avg_price="10"
    )
    api = peer.writer()
    peer.fail = "reply"
    with pytest.raises(b.Uncertain):
        api.submit(BUY, peer.claim)
    peer.fail = ""
    peer.add(partial)
    with pytest.raises(b.Unavailable, match="crypto_budget"):
        api.submit(BUY, peer.claim)
    assert peer.api().find("demo-1").quantity == D(".003")
    assert peer.events.count("claim") == 1 and len(peer.wires) == 2


@pytest.mark.parametrize("symbol", ["ABC/USD", "ABCUSD"])
def test_split_reserved_balance_and_empty_order_list(peer, symbol):
    rows = view_rows()
    rows[1] = [position(symbol=symbol, qty="0.999999999", qty_available="0")]
    view = peer.view(rows)
    assert not view.working and not view.foreign
    assert view.coins[PAIR].quantity == D(".999999999")
    assert view.coins[PAIR].available == 0


def test_preserve_all_ten_pairs_and_cash(peer):
    names = [f"AB{i}/USD" for i in range(10)]
    peer.add(
        account(),
        [],
        [],
        [asset(n) for n in reversed(names)],
        {"quotes": {n: quote() for n in names}},
    )
    view = peer.api().view(names)
    assert list(view.coins) == names
    assert all(c.quantity == c.available == 0 for c in view.coins.values())
    assert peer.wires[-1].host == DATA
    assert (
        peer.wires[-1]
        .request()[1]
        .endswith(
            "?symbols=" + "%2C".join(n.replace("/", "%2F") for n in names) + " HTTP/1.1"
        )
    )


def test_long_decimal_wire_numbers_and_quotes_in_scientific_notation(peer):
    peer.add(account(), [position()], [], [asset(price_increment="0.000000001")])
    peer.packets.append(
        packet(
            b'{"quotes":{"ABC/USD":{"t":"2026-01-04T23:59:59Z",'
            b'"bp":101010101.010000001,"ap":101010101.010000002,'
            b'"bs":1e-9,"as":1e-9}}}'
        )
    )
    view = peer.api().view([PAIR])
    assert view.coins[PAIR].bid == D("101010101.010000001")
    assert view.coins[PAIR].ask == D("101010101.010000002")


@pytest.mark.parametrize(
    "changes",
    [
        {"account_blocked": True},
        {"trade_suspended_by_user": True},
        {"trading_blocked": True},
        {"status": "SUSPENDED"},
        {"crypto_status": "INACTIVE"},
        {"crypto_status": None},
    ],
)
def test_account_holds(peer, changes):
    values = view_rows()
    values[0] = account(**changes)
    assert peer.view(values).blocked


@pytest.mark.parametrize(
    "changes",
    [
        {"cash": True},
        {"cash": -1},
        {"cash": "-0"},
        {"cash": None},
        {"id": "malformed/"},
        {"currency": "EUR"},
        {"trading_blocked": 0},
        {"trade_suspended_by_user": "no"},
        {"account_blocked": None},
        {"id": ""},
        {"cash": "1e-5"},
    ],
)
def test_no_coercion_of_account(peer, changes):
    with pytest.raises(b.Unavailable):
        peer.view([account(**changes)])
    assert len(peer.wires) == 1


def test_unexpected_activity_remains_visible(peer):
    rows = view_rows()
    rows[1] += [
        position(symbol="ABC", asset_class="us_equity"),
        position(symbol="BTCUSD"),
        position(symbol="XXX", side="short"),
    ]
    rows[2] = [
        accepted(
            symbol="X",
            asset_class="us_equity",
            client_order_id="demo-3",
            id="00000000-0000-4000-8000-000000000003",
        ),
        accepted(time_in_force="gtc"),
        accepted(symbol="DEF/USD", id=SECOND, client_order_id="demo-2"),
    ]
    result = peer.view(rows)
    assert result.foreign == ("ABC", "BTC/USD", "XXX", "X", PAIR, "DEF/USD")
    assert result.working == ("demo-3", "demo-1", "demo-2")


@pytest.mark.parametrize(
    "bad",
    [
        [position(), position(symbol=PAIR)],
        [position(qty="0")],
        [position(qty_available="0.02")],
        [position(qty_available=None)],
        [position(qty="-1")],
        [position(symbol="ABC\n")],
        [position()] * 101,
        {},
        [None],
    ],
)
def test_inventory_cannot_be_inferred(peer, bad):
    with pytest.raises(b.Unavailable):
        peer.view([account(), bad])


@pytest.mark.parametrize(
    "bad",
    [
        [accepted()] * 101,
        [accepted(), accepted(id=SECOND)],
        [accepted(), accepted(client_order_id="second")],
    ],
)
def test_no_truncation_duplicate_orders_or_settled_open_order(peer, bad):
    with pytest.raises(b.Unavailable):
        peer.view([account(), [], bad])


@pytest.mark.parametrize(
    "bad",
    [
        [asset(), asset()],
        [asset(tradable=1)],
        [asset(fractionable=False)],
        [asset(marginable=True)],
        [asset(shortable=True)],
        [asset(**{"class": "us_equity"})],
        [asset(min_order_size="0")],
        [asset(min_trade_increment="-1")],
        [asset(price_increment="nan")],
        [asset()] * 1025,
    ],
)
def test_asset_rules_are_required(peer, bad):
    rows = view_rows()
    rows[3] = bad
    with pytest.raises(b.Unavailable):
        peer.view(rows)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"quotes": {"DEF/USD": quote()}},
        {"quotes": {PAIR: quote(), "DEF/USD": quote()}},
    ],
)
def test_inconsistent_quote_batch_remains_unavailable(peer, bad):
    with pytest.raises(b.Unavailable):
        peer.view([*view_rows()[:4], bad])


@pytest.mark.parametrize(
    "bad",
    [
        {"quotes": {}},
        {"quotes": {PAIR: {"bp": 10, "bs": 2, "t": NOW.isoformat()}}},
        *[
            {"quotes": {PAIR: quote(**changes)}}
            for changes in (
                {"ap": 0},
                {"bp": 0},
                {"bp": 10.26},
                {"bs": 0},
                {"as": 0},
                {"bp": False},
                {"t": None},
                {"t": "2026-01-04T23:59:59"},
                {"t": (NOW - b.QUOTE_AGE - timedelta(microseconds=1)).isoformat()},
                {"t": "2026-01-05T00:00:00Z"},
                {"t": "2026-13-30T13:01:01Z"},
                {"S": "DEF/USD"},
            )
        ],
    ],
)
def test_missing_one_sided_stale_crossed_or_mismatched_quote(peer, bad):
    view = peer.view([*view_rows()[:4], bad])
    coin = view.coins[PAIR]
    assert coin.quantity == D("0.0129675")
    assert coin.bid is coin.ask is coin.quoted_at is None


def test_calendar_bound_and_clock_rollback(peer, monkeypatch):
    rows = view_rows()
    age = b.QUOTE_AGE - timedelta(microseconds=1)
    rows[4]["quotes"][PAIR]["t"] = (NOW - age).isoformat()
    assert peer.view(rows).coins[PAIR].quoted_at == NOW - age
    sequence = iter((NOW,) * 4 + (NOW - timedelta(seconds=4),))
    monkeypatch.setattr(b, "_now", lambda: next(sequence))
    with pytest.raises(b.Unavailable):
        peer.view(rows)


@pytest.mark.parametrize(
    "names",
    [
        [],
        PAIR,
        [PAIR, PAIR],
        ["ABCUSD"],
        ["/USD"],
        ["USD/USD"],
        ["ABC/USDT"],
        ["ABC/USD?evil"],
        ["AA/USD\r\n"],
        [123],
        [f"A{i}/USD" for i in range(11)],
    ],
)
def test_reject_bad_universe_before_key_access(peer, names):
    with pytest.raises(b.Unavailable):
        peer.api().view(names)
    assert not peer.events


@pytest.mark.parametrize(
    "bad",
    [
        {"client": "x" * 49},
        {"client": "x?a"},
        {"client": "%0d"},
        {"side": "short"},
        {"quantity": 1},
        {"limit": "1"},
        {"limit": D("-0")},
        {"quantity": D(0)},
        {"quantity": D("1e-23")},
        {"quantity": D("NaN")},
        {"limit": D("sNaN")},
        {"quantity": D("Infinity")},
        {"limit": D("1e100000")},
        {"pair": "X/USD/.."},
        {"quantity": D("20000")},
    ],
)
def test_invalid_orders_never_reach_a_claim(peer, bad):
    with pytest.raises(b.Unavailable):
        peer.writer().submit(replace(BUY, **bad), peer.claim)
    assert not peer.events


@pytest.mark.parametrize(
    "changes",
    [
        {"side": "sell"},
        {"pair": "DEF/USD"},
        {"limit": D("10.26")},
        {"quantity": D("0.012")},
        {"client": "demo-2"},
    ],
)
def test_post_bound_to_exact_intent_not_just_the_name(peer, changes):
    with pytest.raises(b.Unavailable):
        peer.writer().submit(replace(BUY, **changes), peer.claim)
    assert not peer.events


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "not-uuid"},
        {"asset_class": "us_equity"},
        {"symbol": "ABC/BTC"},
        {"client_order_id": "different"},
        {"type": "market"},
        {"order_type": "trailing_stop"},
        {"time_in_force": "gtc"},
        {"extended_hours": True},
        {"legs": [{"id": BID}]},
        {"order_class": "oco"},
        {"replaced_by": SECOND},
        {"replaces": SECOND},
        {"group_id": SECOND},
        {"notional": "250"},
        {"trail_percent": "5"},
        {"side": "unknown"},
        {"stop_price": "10"},
        {"status": "replaced"},
        {"filled_qty": "0.001"},
        {"filled_avg_price": "0"},
        {"status": "filled"},
        {"status": "partially_filled"},
        {"status": "partially_filled", "filled_qty": "0.014", "filled_avg_price": "10"},
        {"status": "partially_filled", "filled_qty": "0.013", "filled_avg_price": "10"},
        {"status": "filled", "filled_qty": "0.013", "filled_avg_price": "10.26"},
        {"status": "canceled", "filled_qty": "0.005", "filled_avg_price": None},
        {"status": "rejected", "filled_qty": "0.005", "filled_avg_price": "10"},
        {"qty": "-0.001"},
        {"limit_price": "-1"},
    ],
)
def test_lookup_rejects_inconsistent_or_unsupported_order(peer, bad):
    peer.add(accepted(**bad))
    with pytest.raises(b.Unavailable) as error:
        peer.api().find(BUY.client)
    assert not isinstance(error.value, b.Uncertain)


def test_exact_sale_and_cumulative_average(peer):
    order = replace(BUY, side="sell", quantity=D("1E-7"), limit=D("11"))
    peer.add(
        accepted(
            qty="0.00000010",
            side="sell",
            limit_price="11",
            status="filled",
            filled_qty="0.0000001",
            filled_avg_price="11.000001",
        )
    )
    assert peer.writer(order).submit(order, peer.claim).order == order
    peer.add(
        accepted(
            qty="0.00000010",
            side="sell",
            limit_price="11",
            status="filled",
            filled_qty="0.0000001",
            filled_avg_price="11.000001",
        )
    )
    fill = peer.api().find(order.client)
    assert fill.order == order and fill.price == D("11.000001")
    assert fill.quantity == D("0.0000001")
    assert json.loads(peer.wires[0].request()[2])["qty"] == "0.0000001"
    peer.add(
        accepted(
            side="sell", status="filled", filled_qty="0.013", filled_avg_price="10"
        )
    )
    with pytest.raises(b.Unavailable):
        peer.api().find("demo-1")


@pytest.mark.parametrize(
    "wrong",
    [
        accepted(side="sell"),
        accepted(client_order_id="x"),
        accepted(symbol="DEFUSD"),
        accepted(qty="0.010"),
        accepted(limit_price="10"),
        {},
        [],
        {"status": "filled"},
    ],
)
def test_bad_acknowledgment_cannot_trigger_another_write(peer, wrong):
    peer.add(wrong)
    api = peer.writer()
    with pytest.raises(b.Uncertain):
        api.submit(BUY, peer.claim)
    with pytest.raises(b.Unavailable, match="crypto_budget"):
        api.submit(BUY, peer.claim)
    assert len(peer.wires) == peer.events.count("claim") == 1


@pytest.mark.parametrize(
    "status", [204, 301, 307, 400, 401, 403, 404, 409, 422, 429, 500, 503]
)
def test_duplicate_name_redirect_refusal_and_rejections_are_uncertain(peer, status):
    peer.packets.append(
        packet(
            {"message": "private duplicate name"},
            status,
            "Location: https://other.invalid/\r\n",
        )
    )
    with pytest.raises(b.Uncertain) as error:
        peer.writer().submit(BUY, peer.claim)
    assert len(peer.wires) == 1 and peer.events.count("claim") == 1
    assert "private" not in str(error.value)


@pytest.mark.parametrize("status", [200, 404, 422, 500])
def test_cancel_race_does_not_signal_flat_or_repeat(peer, status):
    api = peer.cancel()
    peer.packets.append(packet({}, status))
    with pytest.raises(b.Uncertain):
        api.cancel(BID)
    with pytest.raises(b.Unavailable, match="crypto_budget"):
        api.cancel(BID)
    assert peer.events.count("claim") == 1
    peer.add(accepted(status="filled", filled_qty="0.013", filled_avg_price="10.25"))
    assert peer.api().find(BUY.client).quantity == BUY.quantity


@pytest.mark.parametrize(
    "bad",
    [
        packet(b"[]", extra="Content-Encoding: gzip\r\n"),
        packet(b"{}", extra="Content-Length: 2\r\n"),
        packet(b"{}", extra="Transfer-Encoding: chunked\r\n"),
        packet(b"{}", extra="Transfer-Encoding: invalid\r\n", length=False),
        packet(b"{}", length=False, extra="Content-Length: 4194305\r\n"),
        packet(b"{}", length=False, extra="Content-Length: 20\r\n"),
        packet(b"{}").replace(b"application/json", b"text/html"),
        packet(b'{"quantity":1,"quantity":1}'),
        packet(b'{"qty": NaN}'),
        packet(b"null"),
        packet(b"[]\x00"),
        packet(b"\xff"),
        packet(b"[" * 34 + b"]" * 34),
        packet(b"1"),
        packet(b"{", extra="Content-Length: -1\r\n", length=False),
        b"garbage\r\n\r\n",
    ],
)
def test_bad_framing_bad_json_or_failed_response_after_submit(peer, bad):
    peer.packets.append(bad)
    with pytest.raises(b.Uncertain):
        peer.writer().submit(BUY, peer.claim)
    assert peer.events.count("claim") == len(peer.wires) == 1


def test_chunked_and_bounded_unframed_body(peer, monkeypatch):
    raw = json.dumps(accepted()).encode()
    chunks = b"%x\r\n" % len(raw) + raw + b"\r\n0\r\n\r\n"
    peer.packets.append(
        packet(chunks, extra="Transfer-Encoding: chunked\r\n", length=False)
    )
    assert peer.api().find(BUY.client).order == BUY
    monkeypatch.setattr(b, "_MAX_BODY", len(raw))
    peer.packets.append(packet(raw, length=False))
    assert peer.api().find(BUY.client).order == BUY
    peer.packets.append(packet(raw + b" ", length=False))
    with pytest.raises(b.Unavailable):
        peer.api().find(BUY.client)


@pytest.mark.parametrize(
    "case", ["connect", "claim", "denied", "stopped", "timeout", "lost"]
)
def test_no_order_bytes_on_failed_preflight(peer, case):
    peer.fail = case
    api = peer.writer()

    def claim():
        peer.claim()
        if case == "claim":
            raise b.Unavailable("claimed", "Already spent.")
        if case == "denied":
            return False
        if case == "timeout":
            peer.elapsed = 15
        if case == "lost":
            peer.wires[0].close()
            peer.wires[0].owner.sock = None

    expected = b.Uncertain if case in {"timeout", "lost", "stopped"} else b.Unavailable
    with pytest.raises(expected):
        api.submit(BUY, claim)
    assert "send" not in peer.events
    assert peer.events.count("claim") == int(case != "connect")
    with pytest.raises(b.Unavailable, match="crypto_budget"):
        api.submit(BUY, peer.claim)


def test_each_call_rechecks_clock_and_request_cap(peer):
    api = peer.api()
    peer.packets.extend(packet({"code": 40410000}, 404) for _ in range(32))
    for _ in range(32):
        assert api.find("demo-1") is None
    with pytest.raises(b.Unavailable, match="crypto_budget"):
        api.find("demo-1")
    assert peer.events.count("quota") == 32
    other = peer.api()
    peer.elapsed = 25
    with pytest.raises(b.Unavailable, match="crypto_timeout"):
        other.find("demo-1")
    assert peer.events.count("quota") == 32 and peer.events.count("worker") == 1


def test_first_write_error_remains_uncertain_and_never_retried(peer):
    peer.fail = "send"
    with pytest.raises(b.Uncertain):
        peer.writer().submit(BUY, peer.claim)
    assert peer.events.count("send") == peer.events.count("claim") == 1
    assert peer.events[-1] == "close"


def test_default_worker_no_write_no_host_injection_or_scope_reuse(peer):
    api = peer.api()
    raw = b.HTTPS(peer.reserve)
    for fn in (
        lambda: api.submit(BUY, peer.claim),
        lambda: api.cancel(BID),
        lambda: peer.writer().cancel(BID),
        lambda: peer.cancel().submit(BUY, peer.claim),
        lambda: peer.writer().find("demo-1"),
        lambda: peer.cancel().cancel(SECOND),
        lambda: peer.cancel().cancel("../orders"),
        lambda: peer.writer().submit(BUY, None),
        lambda: b.HTTPS(peer.reserve, intent=BUY),
        lambda: b.HTTPS(peer.reserve, cancel_id=BID),
        lambda: b.HTTPS(peer.reserve, intent=BUY, cancel_id=BID),
        lambda: raw.read("/v2/orders"),
        lambda: raw.read("find", ()),
        lambda: raw.read("account", ("abc",)),
        lambda: raw.read("quotes", ("ABC/USD?evil",)),
        lambda: raw.read("find", ("%2f",)),
        lambda: raw.read("submit"),
        lambda: raw.read("cancel"),
        lambda: raw.read("https://other.invalid/"),
        lambda: raw.read("positions\r\n"),
    ):
        with pytest.raises(b.Unavailable):
            fn()
    assert not peer.events


def test_concurrent_claim_is_exactly_once(peer):
    peer.add(accepted())
    writer = peer.writer()

    def try_once(_):
        try:
            writer.submit(BUY, peer.claim)
            return BUY
        except b.Unavailable as err:
            return str(err)

    with ThreadPoolExecutor(max_workers=8) as group:
        results = list(group.map(try_once, range(40)))
    assert results.count(BUY) == 1 and results.count("crypto_budget") == 39
    assert peer.events.count("claim") == len(peer.wires) == 1


def test_real_utc_clock_shape_and_no_worker_on_import():
    before = datetime.now(UTC)
    assert before <= b._now() <= datetime.now(UTC)


@pytest.mark.parametrize("update", [{"tradable": False}, {"status": "inactive"}])
def test_trading_can_be_blocked_while_inventory_remains(peer, update):
    values = view_rows()
    values[3] = [asset(**update)]
    item = peer.view(values).coins[PAIR]
    assert item.quantity and item.tradable is False


@pytest.mark.parametrize(
    "change", [{"min_order_size": "1e-7"}, {"price_increment": "0.0000000001"}]
)
def test_reject_unsupported_increment_precisions(peer, change):
    values = view_rows()
    values[3] = [asset(**change)]
    with pytest.raises(b.Unavailable):
        peer.view(values)


@pytest.mark.parametrize(
    "changes",
    [
        {"bp": 10.002},
        {"ap": 10.251},
        {"bp": "10"},
        {"as": "1"},
        {"bs": True},
        {"t": (NOW - b.QUOTE_AGE).isoformat()},
    ],
)
def test_off_tick_or_wrong_shape_or_exact_age_limit(peer, changes):
    rows = view_rows()
    rows[4]["quotes"][PAIR] = quote(**changes)
    coin = peer.view(rows).coins[PAIR]
    assert coin.quantity == D("0.0129675")
    assert coin.bid is coin.ask is coin.quoted_at is None


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"code": "40410000"},
        {"code": 404},
        {"code": 40410001},
        {"code": 40410000.0},
        {"code": 40410000, "id": BID},
        {"code": 40410000, "message": None},
        [],
        None,
    ],
)
def test_ambiguous_404_never_marks_a_claimed_order_absent(peer, body):
    peer.packets.append(packet(body, 404))
    with pytest.raises(b.Unavailable):
        peer.api().find(BUY.client)


@pytest.mark.parametrize(
    "when",
    [
        b"bad",
        b"Sun, 04 Jan 2026 03:59:59 GMT",
        b"Mon, 04 Jan 2026 23:59:59 GMT",
        b"Sun, 04 Xxx 2026 23:59:59 GMT",
        b"Sun, 04 Jan 2026 23:59:59 PST",
        b"Sun, 04 Jan 2026 23:59:59 GMT\r\nDate: Sun, 04 Jan 2026 23:59:59 GMT",
    ],
)
def test_missing_wrong_weekday_skew_or_ambiguous_provider_clock(peer, when):
    peer.packets.append(
        packet(accepted()).replace(b"Sun, 04 Jan 2026 23:59:59 GMT", when)
    )
    with pytest.raises(b.Unavailable):
        peer.api().find(BUY.client)


def test_provider_date_and_not_client_time_is_preserved(peer, monkeypatch):
    monkeypatch.setattr(b, "_now", lambda: NOW + timedelta(seconds=1))
    assert peer.view(view_rows()).at == NOW


def test_provider_clock_moving_back_between_reads(peer):
    peer.add(*view_rows())
    peer.packets[-1] = peer.packets[-1].replace(b"23:59:59 GMT", b"23:59:58 GMT")
    with pytest.raises(b.Unavailable):
        peer.api().view((PAIR,))


def test_report_every_suspicious_open_order_even_if_name_is_known(peer):
    rows = view_rows()
    rows[2] = [accepted(status="canceled")]
    view = peer.view(rows)
    assert view.working == (BUY.client,) and view.foreign == (PAIR,)


def test_zero_fill_rejected_is_terminal_and_zero_price(peer):
    peer.add(accepted(status="rejected"))
    assert peer.api().find(BUY.client) == b.Fill(BUY, True, D(0), D(0), BID)


def test_partial_is_open_and_gross_after_post(peer):
    peer.add(
        accepted(
            status="partially_filled", filled_qty="0.003", filled_avg_price="10.24"
        )
    )
    assert peer.api().find(BUY.client) == b.Fill(
        BUY, False, D("0.003"), D("10.24"), BID
    )


@pytest.mark.parametrize("where", ["keys", "reserve", "claim", "stop"])
def test_callback_and_storage_exceptions_never_send_or_leak(peer, monkeypatch, where):
    def private_failure():
        raise KeyError("nonpublic data")

    if where == "keys":
        monkeypatch.setattr(b.alpaca, "credentials", private_failure)
    else:
        setattr(peer, "stopped" if where == "stop" else where, private_failure)
    expected = b.Uncertain if where == "stop" else b.Unavailable
    with pytest.raises(expected) as exc:
        peer.writer().submit(BUY, peer.claim)
    assert "send" not in peer.events
    assert "nonpublic" not in str(exc.value)
    if where == "reserve":
        assert not peer.events


def test_two_separate_writers_both_require_the_same_durable_claim(peer):
    seen = set()

    def once():
        if BUY in seen:
            raise b.Unavailable("spent")
        seen.add(BUY)

    peer.add(accepted())
    peer.writer().submit(BUY, once)
    with pytest.raises(b.Unavailable):
        peer.writer().submit(BUY, once)
    assert len(seen) == 1 and len(peer.wires) == 2
    assert peer.wires[0].wire and not peer.wires[1].wire


def test_cancellation_with_unexpected_body_never_means_success(peer):
    peer.packets.append(packet(b"{}", 204))
    with pytest.raises(b.Uncertain):
        peer.cancel().cancel(BID)


def test_time_runs_out_during_a_response(peer, monkeypatch):
    def slow_read(self, mode):
        peer.elapsed = 26.0
        return BytesIO(packet(accepted()))

    monkeypatch.setattr(Memory, "makefile", slow_read)
    with pytest.raises(b.Uncertain):
        peer.writer().submit(BUY, peer.claim)
    assert peer.events.count("claim") == 1


def test_local_policy_denies_an_unverified_tls_context(peer, monkeypatch):
    def bad_context():
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        return ctx

    monkeypatch.setattr(b.ssl, "create_default_context", bad_context)
    with pytest.raises(b.Unavailable):
        peer.writer().submit(BUY, peer.claim)
    assert peer.events == ["quota", "worker"]


def test_fee_book_interoperation_and_gross_versus_available(peer):
    from signal_foundry.trading.crypto_book import Book, Held, settle

    peer.add(accepted(status="filled", filled_qty="0.013", filled_avg_price="10.25"))
    fill = peer.api().find(BUY.client)
    view = peer.view(view_rows())
    recorded = Book(Held(D(500)), {PAIR: Held()})
    updated = settle(recorded, view, (BUY, fill))
    assert updated and updated.cash.quantity == D("499.86675")
    assert updated.coins[PAIR].quantity == D("0.0129675") < fill.quantity
    assert settle(recorded, view, (replace(BUY, client="demo-3"), fill)) is None


def test_distinct_foreign_positions_must_not_exceed_the_limit(peer):
    values = view_rows()
    values[1] = [position(symbol=f"CD{i}USD") for i in range(101)]
    with pytest.raises(b.Unavailable, match="crypto_rows"):
        peer.view(values)
    assert len(peer.wires) == 2


def test_duplicate_key_in_otherwise_valid_order_is_rejected(peer):
    payload = json.dumps(accepted()).encode()
    peer.packets.append(packet(b'{"qty":"0.100",' + payload[1:]))
    with pytest.raises(b.Unavailable):
        peer.api().find(BUY.client)


def test_expiry_while_decoding_does_not_publish_a_late_reply(peer, monkeypatch):
    def slow_parse(*args, **kwargs):
        result = json.loads(*args, **kwargs)
        peer.elapsed = 26.0
        return result

    monkeypatch.setattr(b, "json", SimpleNamespace(loads=slow_parse))
    peer.add(accepted())
    with pytest.raises(b.Uncertain):
        peer.writer().submit(BUY, peer.claim)


def test_streaming_limit_precedes_the_decoder(peer, monkeypatch):
    called = []

    def spy(*args):
        called.append(True)
        raise ValueError

    monkeypatch.setattr(b, "decode", spy)
    monkeypatch.setattr(b, "_MAX_BODY", 16)
    peer.packets.append(packet(b" " * 17, length=False))
    with pytest.raises(b.Unavailable):
        peer.api().find(BUY.client)
    assert not called


@pytest.mark.parametrize(
    "change", [{"side": "short"}, {"asset_class": "us_equity", "symbol": PAIR}]
)
def test_never_normalize_an_unexpected_holding_as_owned(peer, change):
    rows = view_rows()
    rows[1] = [position(**change)]
    view = peer.view(rows)
    assert view.foreign == (PAIR,) and view.coins[PAIR].quantity == 0


@pytest.mark.parametrize(
    "change", [{"quantity": D("0.0000000001")}, {"limit": D("10.0000000001")}]
)
def test_outgoing_fractional_precision_is_bounded_before_admission(peer, change):
    with pytest.raises(b.Unavailable):
        peer.writer(replace(BUY, **change))
    assert not peer.events


@pytest.mark.parametrize("offset", [-1, 3, 16, 3600])
def test_wall_clock_jump_after_claim_sends_nothing(peer, monkeypatch, offset):
    api = peer.writer()

    def recovered():
        peer.claim()
        monkeypatch.setattr(b, "_now", lambda: NOW + timedelta(seconds=offset))

    peer.add(accepted())
    with pytest.raises(b.Uncertain):
        api.submit(BUY, recovered)
    assert peer.events.count("claim") == 1
    assert "send" not in peer.events


def test_rollover_after_claim_refuses_a_purchase_but_not_a_sale(peer, monkeypatch):
    def cross():
        peer.claim()
        monkeypatch.setattr(b, "_now", lambda: NOW + timedelta(seconds=1))
        peer.elapsed += 1.0

    api = peer.writer()
    with pytest.raises(b.Uncertain):
        api.submit(BUY, cross)
    assert "send" not in peer.events
    monkeypatch.setattr(b, "_now", lambda: NOW)
    sale = replace(BUY, side="sell")
    peer.add(accepted(side="sell"))
    peer.writer(sale).submit(sale, cross)
    assert peer.events.count("claim") == 2
    assert len([w for w in peer.wires if w.wire]) == 1


@pytest.mark.parametrize(
    "wall,elapsed", [(1, 4), (4, 1), (15, 14), (15, 15), (120, 1), (0, -0.1)]
)
def test_check_both_clocks_before_consuming_a_claim(peer, monkeypatch, wall, elapsed):
    anchor = NOW - timedelta(hours=2)
    monkeypatch.setattr(b, "_now", lambda: anchor)
    writer = peer.writer()

    def late_tls(connection):
        connection.sock = Memory(peer, connection.host)
        peer.elapsed = elapsed
        monkeypatch.setattr(b, "_now", lambda: anchor + timedelta(seconds=wall))

    monkeypatch.setattr(b.http.client.HTTPSConnection, "connect", late_tls)
    with pytest.raises(b.Unavailable):
        writer.submit(BUY, peer.claim)
    assert "claim" not in peer.events and "send" not in peer.events


def test_midflight_clock_rollback_within_worker_lifetime_still_stops(peer, monkeypatch):
    anchor = NOW - timedelta(hours=1)
    monkeypatch.setattr(b, "_now", lambda: anchor)
    writer = peer.writer()
    peer.elapsed = 1
    monkeypatch.setattr(b, "_now", lambda: anchor + timedelta(seconds=1))

    def rollback():
        peer.claim()
        monkeypatch.setattr(b, "_now", lambda: anchor + timedelta(milliseconds=999))

    with pytest.raises(b.Uncertain):
        writer.submit(BUY, rollback)
    assert "claim" in peer.events and "send" not in peer.events


def test_cancellation_with_stalled_monotonic_clock_is_also_guarded(peer, monkeypatch):
    def suspend():
        peer.claim()
        monkeypatch.setattr(b, "_now", lambda: NOW + timedelta(hours=1))

    cancel = peer.api(cancel_id=BID, cancel_claim=suspend)
    with pytest.raises(b.Uncertain):
        cancel.cancel(BID)
    assert "claim" in peer.events and "send" not in peer.events


def test_unexpired_bounded_delay_can_still_reach_the_peer(peer, monkeypatch):
    then = NOW - timedelta(seconds=14, milliseconds=500)
    monkeypatch.setattr(b, "_now", lambda: then)
    writer = peer.writer()

    def advance():
        peer.claim()
        peer.elapsed = 14
        monkeypatch.setattr(b, "_now", lambda: NOW)

    peer.add(accepted())
    assert writer.submit(BUY, advance).order == BUY
    assert peer.events.count("claim") == 1 and peer.wires[0].wire


@pytest.mark.parametrize(
    "assets",
    [
        [],
        [asset("XYZ/USD")],
        [asset(status="inactive")],
        [{"class": "crypto", "status": "inactive", "symbol": PAIR}],
        [{"class": "crypto", "status": "active", "symbol": PAIR, "tradable": False}],
    ],
)
def test_delisted_pair_remains_held_and_cannot_be_priced(peer, assets):
    from signal_foundry.trading.crypto_book import equity, pick

    rows = view_rows()
    rows[3] = assets
    view = peer.view(rows)
    c = view.coins[PAIR]
    assert c.quantity == c.available == D("0.0129675")
    assert not c.tradable and c.minimum == c.increment == c.price_increment == 0
    assert c.bid is c.ask is c.quoted_at is None
    assert len(peer.wires) == 4 and all(w.host == PAPER for w in peer.wires)
    assert view.at == NOW
    assert equity(view.cash, view) is None
    assert (
        pick(
            {PAIR: D(0)},
            view,
            most={},
            spent={},
            total=D(500),
            cash=view.cash,
            buy=True,
            sell=True,
            leaving=True,
        )
        is None
    )


@pytest.mark.parametrize(
    "failure", ["absent", "crossed", "empty", "old", "inactive", "delisted"]
)
def test_one_quiet_pair_never_masks_an_order_or_another_pair(peer, failure):
    from signal_foundry.trading.crypto_book import equity, pick

    other = "XYZ/USD"
    assets = [asset(other)]
    quotes = {other: quote()}
    if failure != "delisted":
        assets.append(asset(status="inactive" if failure == "inactive" else "active"))
    if failure != "absent":
        overrides = {
            "crossed": {"ap": 9},
            "empty": {"as": 0},
            "old": {"t": (NOW - timedelta(hours=1)).isoformat()},
        }
        quotes[PAIR] = quote(**overrides.get(failure, {}))
    peer.add(
        account(),
        [position(), position(symbol="XYZUSD", qty="0.4", qty_available="0.3")],
        [accepted()],
        assets,
        {"quotes": quotes},
    )
    view = peer.api().view((PAIR, other))
    assert view.working == ("demo-1",) and not view.foreign
    quoted = peer.wires[-1].request()[1]
    if failure in ("inactive", "delisted"):
        assert quoted.endswith("?symbols=XYZ%2FUSD HTTP/1.1")
    else:
        assert quoted.endswith("?symbols=ABC%2FUSD%2CXYZ%2FUSD HTTP/1.1")
    lost, valid = view.coins[PAIR], view.coins[other]
    assert lost.bid is lost.ask is lost.quoted_at is None
    assert lost.quantity == D("0.0129675")
    assert valid.bid == 10 and valid.ask == D("10.25") and valid.quantity == D("0.4")
    assert equity(view.cash, view) is None
    # Only check the selector after independently settling the open order.
    clear = replace(view, working=())
    offer = pick(
        {PAIR: D(0), other: D(0)},
        clear,
        most={},
        spent={},
        total=D(500),
        cash=view.cash,
        buy=False,
        sell=True,
        leaving=True,
    )
    assert offer and offer[:3] == (other, "sell", D("0.3"))


def test_partial_snapshot_can_still_reconcile_a_known_fill(peer):
    from signal_foundry.trading.crypto_book import Book, Held, settle

    peer.add(accepted(status="filled", filled_qty="0.013", filled_avg_price="10.25"))
    fill = peer.api().find(BUY.client)
    rows = view_rows()
    rows[4] = {"quotes": {}}
    view = peer.view(rows)
    updated = settle(Book(Held(D(500)), {PAIR: Held()}), view, (BUY, fill))
    assert updated and updated.coins[PAIR].quantity == D("0.0129675")
    assert view.coins[PAIR].bid is None


def test_no_active_pairs_need_no_quote_service_to_see_inventory(peer):
    names = ("ZZZ/USD", PAIR, "HHH/USD")
    peer.add(
        account(),
        [position()],
        [accepted()],
        [asset(status="inactive"), asset("ZZZ/USD", tradable=False)],
    )
    view = peer.api().view(names)
    assert len(peer.wires) == 4 and not peer.packets
    assert view.working == (BUY.client,)
    assert view.coins[PAIR].quantity > 0
    assert tuple(view.coins) == names
    assert not any(coin.tradable for coin in view.coins.values())
    assert all(coin.bid is None and coin.ask is None for coin in view.coins.values())


def test_absent_quote_service_is_never_confused_with_an_inactive_pair(peer):
    peer.add(account(), [], [], [asset()])
    peer.packets.append(packet({"message": "outage"}, 503))
    with pytest.raises(b.Unavailable):
        peer.api().view((PAIR,))
    assert peer.wires[-1].host == DATA


@pytest.mark.parametrize(
    "power",
    ["0", "0.000000001", "18.039", "499.86675", "3000.000000001", 4],
)
def test_spot_power_is_distinct_from_cash_and_generic_credit(peer, power):
    rows = view_rows()
    rows[0].update(
        non_marginable_buying_power=power, buying_power="30000", cash="499.86675"
    )
    view = peer.view(rows)
    assert view.cash == D("499.86675")
    assert view.buying_power == D(power)
    assert view.blocked is False
    assert view.coins[PAIR].available > 0


@pytest.mark.parametrize(
    "bad",
    [None, False, "-1", "-0", "1.00e1", "nan", " 4", "1" * 19, [], {}],
)
def test_invalid_spot_power_never_falls_back_to_other_funds(peer, bad):
    rows = view_rows()
    rows[0].update(non_marginable_buying_power=bad, buying_power="30000")
    with pytest.raises(b.Unavailable):
        peer.view(rows)
    assert len(peer.wires) == 1
    assert "claim" not in peer.events


def test_missing_spot_power_does_not_inherit_cash_or_credit(peer):
    rows = view_rows()
    del rows[0]["non_marginable_buying_power"]
    rows[0]["buying_power"] = "30000"
    with pytest.raises(b.Unavailable):
        peer.view(rows)
    assert len(peer.wires) == 1


def test_fresh_power_changes_neither_cash_nor_previous_observation(peer):
    original = peer.view(view_rows())
    rows = view_rows()
    rows[0]["non_marginable_buying_power"] = "0"
    next_view = peer.view(rows)
    assert original.buying_power == D("499.86")
    assert next_view.buying_power == 0
    assert original.cash == next_view.cash == D("499.86675")
    assert original.coins == next_view.coins and not next_view.blocked
