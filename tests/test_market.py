"""Exercise the paper watch through the same worker, CLI and API as operators."""

from __future__ import annotations

import json
from datetime import timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import signal_foundry.trading.engine as engine_module
import signal_foundry.trading.market as market
from signal_foundry.api import create_app
from signal_foundry.boundary import FoundryError, encode
from signal_foundry.cli import main
from signal_foundry.manager import Manager
from signal_foundry.store import Store
from signal_foundry.trading.alpaca import Alpaca
from signal_foundry.trading.engine import Engine
from signal_foundry.trading.entry import Request, _operate, _paper
from signal_foundry.trading.models import MarketRow, MarketSnapshot
from signal_foundry.trading.service import Action, PaperService
from signal_foundry.trading.store import Journal
from tests.paper_helpers import NOW, ROOT, FixedTime, Vendor, config
from tests.research_helpers import FakeRunner
from tests.test_research_api import HEADERS

PATH = "/v2/stocks/quotes/latest"
START = NOW.isoformat()
FRESH = {"bp": 23.41, "bs": 1, "ap": 23.44, "as": 4, "t": START}
MARKET = Action(operation="market")


class Prices(Vendor):
    def __init__(self):
        super().__init__()
        self.books = {"quotes": {"AAA": FRESH.copy(), "BBB": dict(FRESH, bs=0)}}
        self.trades = {
            "trades": {"AAA": {"p": 23.43, "t": START}, "CCC": {"p": 48.64, "t": START}}
        }
        self.account_changes = {}
        self.clock_changes = {}

    def request(self, host, method, path, **kwargs):
        assert method == "GET" and kwargs.get("body") is None
        if path == "/v2/stocks/trades/latest":
            assert host == "data"
            self.calls.append((host, method, path, kwargs["query"], None))
            return self.trades
        record = super().request(host, method, path, **kwargs)
        if path == PATH:
            assert host == "data"
            return self.books
        assert host == "paper"
        if path == "/v2/account":
            record.update(self.account_changes)
        if path == "/v2/clock":
            record.update(self.clock_changes)
        return record


@pytest.fixture
def watch(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "datetime", FixedTime)
    monkeypatch.setattr(engine_module, "datetime", FixedTime)
    source = Prices()
    selected = config(enabled=False)
    journal = Journal(tmp_path / "private")
    engine = Engine(ROOT, journal, selected, Alpaca(source))
    engine.initialize()
    yield engine, journal, source
    journal.close()


def test_six_gets_one_snapshot_and_local_only_cli(watch, tmp_path, capsys):
    engine, journal, source = watch
    assert engine.status().desk.market.reads == 0
    assert source.calls == []
    result = _paper(engine, MARKET, tmp_path)
    assert result.account_digest is None and result.artifact is None
    view = result.status.desk.market
    assert not view.pending_or_failed and view.reads == 1
    snap = view.snapshot
    assert not view.order_authorized and snap.clock.is_open
    assert [r.state for r in snap.rows] == ["two_sided", "one_sided", "missing"]
    assert snap.rows[0].quote.bid == Decimal("23.41")
    assert not snap.rows[1].quote and not snap.rows[2].at
    assert snap.rows[1].trade is None and snap.rows[2].trade.price == Decimal("48.64")
    assert [c[2] for c in source.calls] == [
        "/v2/account",
        "/v2/positions",
        "/v2/orders",
        PATH,
        "/v2/stocks/trades/latest",
        "/v2/clock",
    ]
    assert source.calls[3][3] == {"symbols": "AAA,BBB,CCC", "feed": "iex"}
    assert source.calls[4][3] == source.calls[3][3]
    assert not journal.order_keys() and journal.get("account") is None
    file = tmp_path / "read.json"
    file.write_bytes(encode(engine.config.wire()))
    args = [
        "--paper-config",
        str(file),
        "--paper-state",
        str(journal.root),
        "paper",
        "market-status",
    ]
    assert main(args) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved == {
        "market": view.wire(),
        "stopped": False,
        "environment": "alpaca-paper",
        "quote_age_seconds": 10,
    }
    assert engine.config.account_digest not in str(saved)
    assert len(source.calls) == 6
    journal.verify()
    journal.stop()
    assert main(args) == 0 and json.loads(capsys.readouterr().out)["stopped"]
    file.write_bytes(encode(config().wire()))
    assert main(args) == 1 and "market_profile" in capsys.readouterr().err


def test_closed_market_and_unpriced_quote_are_explicit(watch):
    engine, _, source = watch
    source.clock_changes.update(is_open=False, next_close="2026-09-09T20:00:00Z")
    source.books["quotes"]["BBB"] = dict(FRESH, bp=0, ap=0)
    source.books["quotes"]["CCC"] = dict(FRESH, t=(NOW - timedelta(days=1)).isoformat())
    engine.market()
    snap = engine.status().desk.market.snapshot
    assert not snap.clock.is_open and snap.rows[1].state == "empty"
    assert snap.rows[2].at == NOW - timedelta(days=1)


@pytest.mark.parametrize(
    "what", ["unbound", "enabled", "state", "intent", "stop", "identity", "symbol"]
)
def test_policy_refusals_precede_credentials(watch, tmp_path, what):
    engine, journal, source = watch
    if what in ("unbound", "enabled"):
        engine.config = config(
            enabled=what == "enabled",
            account_digest=(
                "0" * 64 if what == "unbound" else engine.config.account_digest
            ),
        )
        journal.set("config", engine.config.wire(), kind="fixture")
    if what == "state":
        journal.set("state", "ready", kind="fixture")
    if what == "intent":
        journal.set("order/old", {}, kind="fixture")
    if what == "stop":
        journal.stop()
    if what == "identity":
        journal.set("code", "a" * 64, kind="fixture")
    with pytest.raises(
        FoundryError, match="paper_identity|market_profile|market_symbol"
    ):
        _paper(
            engine,
            Action(operation="market", symbol="AAA" if what == "symbol" else None),
            tmp_path,
        )
    assert source.calls == [] and journal.get("market_attempt") is None


@pytest.mark.parametrize("what", ["positions", "blocked", "digest", "orders"])
def test_check_account_before_data(watch, monkeypatch, what):
    engine, journal, source = watch
    if what == "positions":
        source.positions["AAA"] = 1
    elif what == "blocked":
        source.account_changes["account_blocked"] = True
    elif what == "digest":
        source.account_changes["id"] = "different"
    else:
        monkeypatch.setattr(engine.broker, "open_orders", lambda: (object(),))
    with pytest.raises(FoundryError, match="market_account"):
        engine.market()
    assert engine.status().desk.market.pending_or_failed
    assert journal.get("market_snapshot") is None
    assert not any(c[0] == "data" for c in source.calls)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        dict(FRESH, t="missing"),
        dict(FRESH, t=(NOW + timedelta(seconds=1)).isoformat()),
        dict(FRESH, bp=99),
        dict(FRESH, bp=-1),
        dict(FRESH, bp=float("nan")),
        dict(FRESH, bs=True),
        dict(FRESH, t="2026-12-11"),
        {},
        dict(FRESH, ap="3e-4"),
    ],
)
def test_malformed_quote_is_not_a_missing_price(watch, bad):
    engine, journal, source = watch
    source.books["quotes"]["AAA"] = bad
    with pytest.raises(FoundryError, match="market_data"):
        engine.market()
    assert journal.get("market_snapshot") is None


@pytest.mark.parametrize(
    "books", [None, {}, {"quotes": []}, {"quotes": {"OTHER": FRESH}}]
)
def test_unrecognized_response_refused(watch, books):
    engine, _, source = watch
    source.books = books
    with pytest.raises(FoundryError, match="market_universe"):
        engine.market()


@pytest.mark.parametrize(
    "clock",
    [
        {"timestamp": (NOW - timedelta(seconds=6)).isoformat()},
        {"next_close": START},
        {"is_open": False},
        {"next_open": "2026-09-08T20:00:00Z"},
    ],
)
def test_stale_or_impossible_clock_cannot_publish(watch, clock):
    engine, _, source = watch
    source.clock_changes.update(clock)
    with pytest.raises(FoundryError, match="market_data"):
        engine.market()


def test_attempt_survives_failure_and_cooldown(watch, monkeypatch):
    engine, journal, source = watch
    engine.market()
    saved = engine.status().desk.market.snapshot
    with pytest.raises(FoundryError, match="market_cadence"):
        engine.market()
    assert len(source.calls) == 6

    class Later:
        @staticmethod
        def now(tz):
            return NOW + timedelta(seconds=5)

    monkeypatch.setattr(market, "datetime", Later)
    source.books = {}
    with pytest.raises(FoundryError, match="market_universe"):
        engine.market()
    restored = engine.status().desk.market
    assert (
        restored.snapshot == saved
        and restored.pending_or_failed
        and restored.reads == 2
    )
    journal.set("market_attempt", {"at": START, "reads": 5000}, kind="fixture")
    with pytest.raises(FoundryError, match="market_capacity"):
        engine.market()
    with pytest.raises(ValidationError):
        MarketRow.model_validate({**saved.rows[0].wire(), "quote": None})
    with pytest.raises(ValidationError):
        MarketSnapshot.model_validate(
            {**saved.wire(), "rows": [saved.rows[0].wire()] * 3}
        )
    journal.set("market_snapshot", {**saved.wire(), "feed": "sip"}, kind="fixture")
    with pytest.raises(FoundryError, match="market_identity"):
        engine.status()


def test_independent_stop_during_read_suppresses_publication(watch, monkeypatch):
    engine, journal, source = watch
    get = source.request

    def race(host, method, path, **kwargs):
        if path == PATH:
            journal.stop()
        return get(host, method, path, **kwargs)

    monkeypatch.setattr(source, "request", race)
    with pytest.raises(FoundryError, match="market_profile"):
        engine.market()
    assert engine.status().stopped and journal.get("market_snapshot") is None


def test_exact_worker_permissions_and_narrow_http(watch, monkeypatch, tmp_path):
    engine, journal, source = watch
    file = tmp_path / "market.json"
    file.write_bytes(encode(engine.config.wire()))

    def connect(owner, keys, *, write):
        assert write is None and owner is journal
        return source

    monkeypatch.setattr(engine_module, "credentials", lambda: object())
    monkeypatch.setattr(engine_module, "HTTPS", connect)
    response = _operate(
        journal,
        Request(
            state=str(journal.root),
            config=str(file),
            config_identity=engine.config.identity,
            offline=False,
            action=MARKET,
        ),
    )
    service = PaperService(ROOT, journal.root, file)
    manager = Manager(Store(tmp_path / "research"), FakeRunner())
    with TestClient(
        create_app(lambda: manager, paper_factory=lambda: service),
        base_url="http://127.0.0.1:8765",
    ) as http:
        saved = http.get("/api/v1/paper").json()
        assert saved["desk"]["market"] == response.status.desk.market.wire()
        assert (
            http.post(
                "/api/v1/paper",
                headers=HEADERS,
                json={"operation": "market", "feed": "sip"},
            ).status_code
            == 422
        )
        # The real process can never reach Keychain on a stopped profile.
        assert (
            http.post("/api/v1/paper/stop", headers=HEADERS, json={}).status_code == 200
        )
        result = http.post(
            "/api/v1/paper", headers=HEADERS, json={"operation": "market"}
        )
        assert result.status_code == 409 and "market_profile" in result.text
    assert len(source.calls) == 6


@pytest.mark.parametrize(
    "trades",
    [
        {"trades": {"AAA": None}},
        {"trades": {"AAA": {"p": 0, "t": START}}},
        {"trades": {"AAA": {"p": 1.25, "t": (NOW + timedelta(minutes=1)).isoformat()}}},
        {"trades": {"BAD": {}}},
        {"trades": {"AAA": {"p": "NaN", "t": START}}},
    ],
)
def test_bad_trade_never_becomes_a_last_price(watch, trades):
    engine, journal, source = watch
    source.trades = trades
    with pytest.raises(FoundryError, match="market_data|market_universe"):
        engine.market()
    assert journal.get("market_snapshot") is None
