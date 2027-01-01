"""Mock the TLS socket, never the order guard. No Keychain or network access."""

import json
import subprocess
import sys
from contextlib import closing
from datetime import timedelta
from types import SimpleNamespace

import pytest

from signal_foundry.boundary import FoundryError, encode
from signal_foundry.capital import broker, desk, wire
from signal_foundry.capital.desk import Book, now, place, reconcile
from signal_foundry.capital.drill import synthetic
from signal_foundry.capital.ticket import Mandate, digest, prepare

NUMBER = digest("test-account")
ID = "00000000-0000-0000-0000-000000000001"
KEYS = wire.LiveKeys("fixtureId", "fixtureSecret")
ACCOUNT = {
    "id": ID,
    "account_number": "test-account",
    "currency": "USD",
    "account_blocked": False,
    "trading_blocked": False,
    "trade_suspended_by_user": False,
    "status": "ACTIVE",
    "equity": "200",
    "cash": "200",
    "buying_power": "200",
}


def clock():
    at = now()
    return {
        "timestamp": at.isoformat(),
        "is_open": True,
        "next_open": (at + timedelta(days=1)).isoformat(),
        "next_close": (at + timedelta(hours=1)).isoformat(),
    }


def mandate():
    return Mandate.model_validate(
        {
            **synthetic().wire(),
            "environment": "alpaca-live",
            "symbol": "XYZ",
            "account": digest("alpaca-live:" + NUMBER + ":" + ID),
        }
    )


class Reply:
    def __init__(self, data, status=200, encoding="identity"):
        self.status = status
        self.data = data
        self.encoding = encoding

    def getheader(self, name, default):
        assert name == "Content-Encoding"
        return self.encoding

    def read(self, limit):
        assert limit == wire.MAX_REPLY + 1
        return self.data[:limit]


class Venue:
    """Fixture implements just enough TLS to exercise all guards on both sides."""

    def __init__(self):
        self.posts = []
        self.paths = []
        self.responses = {}
        self.receipt = None
        self.closed = 0
        self.sent = False
        self.lost = False

    def connection(self, host, timeout, context):
        assert host in {"api.alpaca.markets", "data.alpaca.markets"}
        assert 0 < timeout <= 4 and context.check_hostname
        market = self

        class Connection:
            auto_open = True

            def connect(self):
                self.connected = True

            def request(self, method, path, body=None, headers=None):
                assert headers["APCA-API-KEY-ID"] == KEYS.identifier
                assert headers["APCA-API-SECRET-KEY"] == KEYS.secret
                assert (host == wire.MARKET) == ("quotes" in path)
                market.paths.append(path)
                self.path = path
                if method == "GET":
                    assert body is None
                    return
                assert method == "POST" and path == "/v2/orders"
                assert self.connected and self.auto_open is False
                intent = json.loads(body)
                market.posts.append(intent)
                assert intent["side"] == "buy" and intent["qty"] == "1"
                assert intent["client_order_id"].startswith("sfl-")
                assert intent["type"] == "limit" and intent["time_in_force"] == "day"
                assert intent["extended_hours"] is False
                market.receipt = {
                    **intent,
                    "id": ID,
                    "status": "filled",
                    "filled_qty": "1",
                    "filled_avg_price": "25.00",
                }
                market.sent = True
                if market.lost:
                    raise ConnectionError("do not leak provider payload")

            def getresponse(self):
                if self.path in market.responses:
                    result = market.responses[self.path]
                    if isinstance(result, Exception):
                        raise result
                    return result
                if self.path.startswith("/v2/orders:"):
                    return Reply(encode(market.receipt), 200 if market.receipt else 404)
                data = {
                    "/v2/account": {**ACCOUNT, "cash": "175" if market.sent else "200"},
                    "/v2/clock": clock(),
                    "/v2/positions": (
                        [
                            {
                                "symbol": "XYZ",
                                "qty": "1",
                                "asset_class": "us_equity",
                                "side": "long",
                                "market_value": "24.99",
                            }
                        ]
                        if market.sent
                        else []
                    ),
                    "/v2/orders?status=open&limit=101&nested=false": [],
                    "/v2/assets/XYZ": {
                        "symbol": "XYZ",
                        "class": "us_equity",
                        "status": "active",
                        "tradable": True,
                    },
                    "/v2/stocks/quotes/latest?symbols=XYZ&feed=sip": {
                        "quotes": {
                            "XYZ": {
                                "t": now().isoformat(),
                                "bp": 24.99,
                                "ap": 25,
                                "bs": 10,
                                "as": 10,
                            }
                        }
                    },
                    "/v2/orders": market.receipt,
                }[self.path]
                return Reply(encode(data))

            def close(self):
                market.closed += 1

        return Connection()


@pytest.fixture
def mock_venue(tmp_path, monkeypatch):
    for key in wire.DISALLOWED:
        monkeypatch.delenv(key, raising=False)
    venue = Venue()
    monkeypatch.setattr(wire.http.client, "HTTPSConnection", venue.connection)
    with closing(Book(tmp_path)) as book:
        yield venue, book


def test_default_release_has_no_dispatch_authority(mock_venue):
    market, book = mock_venue
    grant = mandate()
    assert wire.RELEASE_MANDATES == frozenset()
    with pytest.raises(FoundryError, match="live_disabled"):
        broker.LiveVenue(KEYS, book, grant, NUMBER)
    assert not market.paths
    reads = wire.LiveReads(KEYS, book)
    assert not hasattr(reads, "transmit")
    check = broker.inspect(reads, NUMBER)
    assert check.working_orders == 0 and check.positions == 0 and check.market_open
    assert "test-account" not in check.model_dump_json() and not check.live_authorized
    assert market.closed == 4
    with pytest.raises(FoundryError, match="live_identity"):
        broker.inspect(reads, digest("another"))
    assert not market.posts


@pytest.mark.parametrize("lost", [False, True])
def test_wire_body_ack_loss_and_exactly_once_recovery(mock_venue, monkeypatch, lost):
    market, book = mock_venue
    market.lost = lost
    grant = mandate()
    # This exact identity exists only in this test, with TLS replaced above.
    monkeypatch.setattr(wire, "RELEASE_MANDATES", frozenset({grant.identity}))
    monkeypatch.setattr(desk, "consent", lambda t: t.identity)
    venue = broker.LiveVenue(KEYS, book, grant, NUMBER)
    t = prepare(grant, venue.snapshot(), "buy", now())
    assert venue.lookup(t) is None
    if lost:
        with pytest.raises(FoundryError, match="live_uncertain") as exc:
            place(book, grant, venue)
        assert "payload" not in exc.value.detail
        assert book.entry("buy").receipt is None
    else:
        place(book, grant, venue)
    # Recovery starts a new, bounded command against the same durable state.
    venue = broker.LiveVenue(KEYS, book, grant, NUMBER)
    pending = book.entry("buy").ticket
    assert pending.identity == book.get("transmitted/buy")
    assert market.posts[0]["limit_price"] == "25.00"
    with pytest.raises(FoundryError, match="manual_conflict"):
        venue.submit(pending, lambda: None)
    assert len(market.posts) == 1
    reconcile(book, grant, venue)
    assert book.entry("buy").reconciled and len(market.posts) == 1
    assert book.status()["reconciled_shares"] == "1"
    with pytest.raises(FoundryError, match="live_binding"):
        venue.lookup(t.model_copy(update={"mandate": digest("other")}))


def test_stop_during_tls_claim_prevents_transmission(mock_venue, monkeypatch):
    market, book = mock_venue
    grant = mandate()
    monkeypatch.setattr(wire, "RELEASE_MANDATES", frozenset({grant.identity}))
    venue = broker.LiveVenue(KEYS, book, grant, NUMBER)
    book.open(grant)
    sample = venue.snapshot()
    t = prepare(grant, sample, "buy", now())

    def interrupted():
        book.claim(grant, t, sample, t.identity)
        book.stop()

    with pytest.raises(FoundryError, match="manual_conflict"):
        venue.submit(t, interrupted)
    assert not market.posts and book.get("stopped")
    with pytest.raises(FoundryError, match="manual_unknown"):
        reconcile(book, grant, venue)


def test_deny_foreign_hosts_untrusted_paths_and_ambiguous_responses(
    mock_venue, monkeypatch
):
    market, book = mock_venue
    reads = wire.LiveReads(KEYS, book)
    for path in [
        "https://example.org",
        "/v2/orders",
        "/v2/account?extra=1",
        "/v2/account\n",
        "/v2/stocks/quotes/latest?symbols=XYZ&feed=iex",
    ]:
        with pytest.raises(FoundryError, match="live_target"):
            reads.get(path)
    assert market.paths == []
    for response, code in [
        (Reply(b"{}", 302), "live_refused"),
        (Reply(b"{}", 404), "live_refused"),
        (Reply(b"{}", encoding="gzip"), "live_refused"),
        (Reply(b""), "live_response"),
        (Reply(b"0" * (wire.MAX_REPLY + 1)), "live_response"),
        (OSError("internal"), "live_unavailable"),
    ]:
        market.responses["/v2/account"] = response
        with pytest.raises(FoundryError, match=code):
            reads.get("/v2/account")
    assert market.closed == 6
    with pytest.raises(FoundryError, match="live_budget"):
        reads._connection("other-host")
    monkeypatch.setenv("SSLKEYLOGFILE", "injected")
    with pytest.raises(FoundryError, match="live_environment"):
        reads.get("/v2/account")
    assert not market.posts


def test_broker_contract_and_clock(mock_venue):
    market, book = mock_venue
    reads = wire.LiveReads(KEYS, book)
    for path, payload, code in [
        ("/v2/account", {**ACCOUNT, "account_blocked": 0}, "live_contract"),
        ("/v2/positions", [{}] * 101, "live_contract"),
        ("/v2/positions", [{"side": "short"}], "live_position"),
        (
            "/v2/clock",
            {**clock(), "timestamp": (now() - timedelta(minutes=1)).isoformat()},
            "live_clock",
        ),
    ]:
        market.responses = {path: Reply(encode(payload))}
        with pytest.raises(FoundryError, match=code):
            broker.inspect(reads, NUMBER)
    market.responses = {
        "/v2/stocks/quotes/latest?symbols=XYZ&feed=sip": Reply(b'{"quotes":{}}')
    }
    with pytest.raises(FoundryError, match="live_quote"):
        broker._quote(reads, "XYZ")


def test_only_dedicated_keychain_and_redaction(mock_venue, monkeypatch):
    _, book = mock_venue
    calls = []

    def fake(command, **kwargs):
        calls.append(command)
        assert kwargs["env"] == {"PATH": "/usr/bin:/bin"}
        return SimpleNamespace(returncode=0, stdout=b"testfixture\n")

    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(sys, "platform", "darwin")
    keys = wire.live_keys()
    assert "testfixture" not in repr(keys)
    assert len(calls) == 2 and all(wire.SERVICE in c and "-w" in c for c in calls)
    assert "api-key-id" in calls[0] and "api-secret-key" in calls[1]
    with pytest.raises(FoundryError, match="live_keys"):
        wire.LiveKeys("PKexample", "testfixture")
    with pytest.raises(FoundryError, match="live_keys"):
        wire.LiveReads(object(), book)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout=b"other"),
    )
    with pytest.raises(FoundryError, match="live_keys"):
        wire.live_keys()

    def fail(*args, **kwargs):
        raise OSError("internal")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(FoundryError, match="live_keys"):
        wire.live_keys()
    monkeypatch.setattr(sys, "platform", "other")
    with pytest.raises(FoundryError, match="live_platform"):
        wire.live_keys()
