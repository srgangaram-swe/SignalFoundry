"""Read-only account projection, FIFO arithmetic and poll boundaries."""

import io
import sys
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from signal_foundry.api import create_app
from signal_foundry.boundary import FoundryError, encode
from signal_foundry.capital import entry, gateway, monitor, wire
from signal_foundry.capital.gateway import Monitor, account_number
from signal_foundry.capital.performance import Portfolio, holdings, summarize
from signal_foundry.manager import Manager
from signal_foundry.store import Store
from tests.paper_helpers import NOW, ROOT
from tests.research_helpers import FakeRunner
from tests.test_capital_adapter import ACCOUNT, NUMBER
from tests.test_research_api import HEADERS


def fill(n, side="buy", qty="1", price="10", symbol="XYZ"):
    return {
        "activity_type": "FILL",
        "symbol": symbol,
        "side": side,
        "type": "fill",
        "qty": qty,
        "price": price,
        "id": str(n) + "::fixture",
        "transaction_time": (
            NOW - timedelta(minutes=10) + timedelta(seconds=n)
        ).isoformat(),
    }


def position(qty="1"):
    return {
        "asset_class": "us_equity",
        "side": "long",
        "symbol": "XYZ",
        "qty": qty,
        "avg_entry_price": "14",
        "current_price": "13",
        "market_value": str(13 * Decimal(qty)),
        "unrealized_pl": str(-Decimal(qty)),
    }


def report(rows, positions=()):
    return summarize("alpaca-paper", NOW, True, False, positions, rows)


def test_fractional_multilot_fifo_matches_cash_flow_and_inventory():
    rows = [
        fill(1, qty="1.5"),
        fill(2, qty="2", price="14"),
        fill(3, "sell", "2.25", "12"),
    ]
    rows[-1]["type"] = "partial_fill"
    data = report(rows, holdings([position("1.25")]))
    assert data.problem is None and data.read_only
    assert data.started.isoformat() == rows[0]["transaction_time"]
    assert [lot.shares for lot in data.ledger] == [Decimal("1.5"), Decimal("0.75")]
    assert [lot.profit for lot in data.ledger] == [Decimal(3), Decimal("-1.5")]
    assert data.ledger[-1].cumulative == data.realized == Decimal("1.5")
    assert data.unrealized == Decimal("-1.25")
    assert data.total == Decimal("0.25")
    assert data.total == Decimal("16.25") + 27 - 28 - 15
    assert "fixture" not in data.model_dump_json()
    assert Portfolio.model_validate(data.wire()) == data


def test_fifo_conservation_for_every_split_of_a_round_trip():
    for units in range(1, 20):
        qty = Decimal(units) / 10
        rows = [
            fill(1),
            fill(2, price="11"),
            fill(3, "sell", str(qty), "12"),
            fill(4, "sell", str(2 - qty), "9"),
        ]
        p = report(rows)
        assert p.fills == 4 and p.total == p.realized == 12 * qty + 9 * (2 - qty) - 21
        assert p.unrealized == 0 and sum(r.shares for r in p.ledger) == 2
    empty = report([])
    assert empty.total == 0 and empty.started is None and not empty.ledger


@pytest.mark.parametrize(
    "rows,why",
    [
        ([fill(1), fill(1)], "ambiguous_sequence"),
        ([fill(3), fill(2)], "ambiguous_sequence"),
        (
            [
                fill(1),
                {
                    **fill(2, symbol="OTH"),
                    "transaction_time": fill(1)["transaction_time"],
                },
                {**fill(3, "sell"), "transaction_time": fill(1)["transaction_time"]},
            ],
            "ambiguous_sequence",
        ),
        ([fill(1, "sell")], "carried_or_changed"),
        ([fill(1)], "carried_or_changed"),
        ([fill(1, "sell_short")], "unsupported"),
        ([{**fill(1), "type": "cancel"}], "unsupported"),
        ([fill(999)], "incomplete"),
        ([fill(-100000)], "incomplete"),
        ([fill(1)] * 400, "incomplete"),
    ],
)
def test_no_totals_for_unsupported_or_missing_history(rows, why):
    p = report(rows)
    assert p.problem == why and not p.ledger
    assert p.total is p.unrealized is p.realized is None
    assert p.fills == len(rows)


def test_carried_inventory_still_visible_and_strict_boundaries():
    p = report([], holdings([position()]))
    assert p.holdings[0].market_value == 13 and p.total is None
    for bad in ["1e6", "NaN", "+1", "-1", 2, "1.0000000000001", "0"]:
        with pytest.raises(ValidationError):
            holdings([position() | {"qty": bad}])
    for bad_positions in [
        [position(), position()],
        [position() | {"side": "short"}],
        [position()] * 101,
        None,
    ]:
        with pytest.raises(FoundryError):
            holdings(bad_positions)
    with pytest.raises(FoundryError, match="watch_capacity"):
        report([fill(1)] * 401)


def fake_read(path):
    if path == "/v2/account":
        return ACCOUNT
    if path == "/v2/positions":
        return []
    if path == "/v2/clock":
        return {
            "timestamp": NOW,
            "is_open": True,
            "next_open": NOW + timedelta(days=1),
            "next_close": NOW + timedelta(hours=3),
        }
    assert wire._READ.fullmatch(path)
    assert path.startswith("/v2/account/activities?activity_types=FILL&after=")
    return [fill(1), fill(2, "sell", price="12")]


def test_paginated_bound_and_local_midnight():
    for month, hour in [(1, "04"), (7, "03")]:
        calls = []

        def read(path, received=calls):
            received.append(path)
            return [fill(n) for n in range(100)]

        day = NOW.replace(month=month).date()
        assert len(monitor._fills(read, day)) == 400
        assert len(calls) == 4 and all(wire._READ.fullmatch(path) for path in calls)
        assert "T" + hour + "%3A59%3A59Z" in calls[0]
        assert "page_token" not in calls[0] and "page_token=99%3A%3Afixture" in calls[1]
    with pytest.raises(FoundryError, match="watch_cursor"):
        monitor._fills(lambda _: [{"id": "x&evil=1"}] * 100, NOW.date())
    with pytest.raises(FoundryError, match="watch_data"):
        monitor._fills(lambda _: [42], NOW.date())


def test_distinct_environments_use_only_get(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "now", lambda: NOW)
    observed = []

    class Paper:
        def __init__(self, budget, keys):
            assert keys == "paper"

        def request(self, host, method, path, query):
            observed.append((host, method, path))
            assert host == "paper" and method == "GET"
            if query:
                assert query["activity_types"] == "FILL"
            return fake_read(path + ("?" + monitor.urlencode(query) if query else ""))

    monkeypatch.setattr(monitor, "credentials", lambda: "paper")
    monkeypatch.setattr(monitor, "HTTPS", Paper)
    monkeypatch.setattr(monitor, "live_keys", lambda: "live")

    def reads(keys, budget):
        assert keys == "live"
        return SimpleNamespace(get=fake_read)

    monkeypatch.setattr(monitor, "LiveReads", reads)
    for mode in ("alpaca-paper", "alpaca-live"):
        data = entry.invoke(
            {
                "environment": mode,
                "operation": "portfolio",
                "state": str(tmp_path / mode),
                "account": NUMBER,
            }
        )
        assert data.total == 2 and data.environment == mode
    assert len(observed) == 5
    with pytest.raises(FoundryError, match="live_identity"):
        entry.invoke(
            {
                "environment": "alpaca-paper",
                "operation": "inspect",
                "state": str(tmp_path / "bad"),
                "account": NUMBER,
            }
        )


def test_reject_wrong_currency_or_account_nonatomic_reads_and_clock_skew(monkeypatch):
    monkeypatch.setattr(monitor, "now", lambda: NOW)
    for change, cause in [
        ({"currency": "GBP"}, "identity"),
        ({"account_number": "other"}, "identity"),
        ({"trading_blocked": 1}, "restriction"),
    ]:
        with pytest.raises(FoundryError, match="watch_" + cause):
            monitor.sample(
                lambda _, updates=change: {**ACCOUNT, **updates}, "alpaca-paper", NUMBER
            )
    positions = iter([[], [position()]])

    def unstable(path):
        return next(positions) if path == "/v2/positions" else fake_read(path)

    with pytest.raises(FoundryError, match="watch_changed"):
        monitor.sample(unstable, "alpaca-live", NUMBER)
    monkeypatch.setattr(monitor, "now", lambda: NOW + timedelta(seconds=6))
    with pytest.raises(FoundryError, match="watch_stale"):
        monitor.sample(fake_read, "alpaca-live", NUMBER)


def test_monitor_single_flight_and_no_reuse_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway, "account_number", lambda _: NUMBER)
    watch = Monitor(ROOT, tmp_path, "alpaca-paper")
    with pytest.raises(FoundryError, match="live_identity"):
        watch.inspect_live()
    monotonic = [0.0]
    monkeypatch.setattr(
        gateway, "time", SimpleNamespace(monotonic=lambda: monotonic[0])
    )
    calls = []

    def fake(root, work, response):
        calls.append(work)
        with pytest.raises(FoundryError, match="watch_busy"):
            watch.read()
        if len(calls) == 2:
            raise FoundryError("failed", "Unavailable")
        if len(calls) == 3:
            return Portfolio(environment="alpaca-live", observed_at=NOW)
        return report([])

    monkeypatch.setattr(gateway, "dispatch", fake)
    a = watch.read()
    monotonic[0] = 4.5
    assert watch.read() is a and len(calls) == 1
    monotonic[0] = 5
    with pytest.raises(FoundryError, match="failed"):
        watch.read()
    with pytest.raises(FoundryError, match="watch_wait"):
        watch.read()
    monotonic[0] = 10
    with pytest.raises(FoundryError, match="watch_identity"):
        watch.read()
    monotonic[0] = 15
    assert watch.read() == a and len(calls) == 4


def test_terminal_only_hidden_account_binding_and_worker_contract(
    tmp_path, monkeypatch
):
    for key in wire.DISALLOWED:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    with pytest.raises(FoundryError, match="terminal_required"):
        account_number("alpaca-live")
    for name in ["stdin", "stderr"]:
        monkeypatch.setattr(sys, name, SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(gateway.getpass, "getpass", lambda _: "foreign:1")
    with pytest.raises(FoundryError, match="watch_identity"):
        account_number("alpaca-live")

    def broken(_):
        raise EOFError()

    monkeypatch.setattr(gateway.getpass, "getpass", broken)
    with pytest.raises(FoundryError, match="watch_input"):
        account_number("alpaca-live")
    monkeypatch.setattr(gateway.getpass, "getpass", lambda _: "test-account")
    assert account_number("alpaca-live") == NUMBER
    monitor = Monitor(ROOT, tmp_path, "alpaca-live")
    for value in [{}, {"result": {}}, {"error": {}}, {"result": {}, "error": {}}]:
        monkeypatch.setattr(
            gateway,
            "execute",
            lambda *a, payload_value=value, **kw: encode(payload_value),
        )
        with pytest.raises(FoundryError, match="operator_protocol"):
            monitor.inspect_live()


def test_http_snapshot_closed_request_no_cache_no_order_route(tmp_path):
    calls = []

    def read():
        calls.append(1)
        return report([])

    watch = SimpleNamespace(read=read)
    app = create_app(
        lambda: Manager(Store(tmp_path / "state"), FakeRunner()), monitor=watch
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as http:
        path = "/api/v1/portfolio"
        assert http.post(path, json={}).status_code == 403
        assert (
            http.post(path, json={"account": "injected"}, headers=HEADERS).status_code
            == 422
        )
        assert (
            http.post(
                path, json={}, headers={**HEADERS, "Origin": "https://example.org"}
            ).status_code
            == 403
        )
        response = http.post(path, json={}, headers=HEADERS)
        assert response.status_code == 200 and len(calls) == 1
        assert response.json() == report([]).wire()
        assert "no-store" in response.headers["cache-control"]
        assert not any(
            "live" in path or "drill" in path for path in app.openapi()["paths"]
        )
