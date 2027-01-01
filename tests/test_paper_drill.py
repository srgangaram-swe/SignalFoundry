"""Offline paper recovery, exact reconciliation and process isolation."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pytest

from signal_foundry.boundary import FoundryError, encode
from signal_foundry.trading import alpaca, engine, paper_drill
from signal_foundry.trading.paper_drill import __main__ as cli
from signal_foundry.trading.paper_drill import _venue, _worker
from signal_foundry.trading.paper_drill._venue import BUY, SELL, Venue
from signal_foundry.trading.paper_drill._worker import DrillJournal, phase


@pytest.fixture
def state(tmp_path, monkeypatch):
    def external(*args, **kwargs):
        pytest.fail("The offline simulation attempted external access")

    for module, name in (
        (engine, "credentials"),
        (alpaca, "credentials"),
        (engine, "HTTPS"),
        (socket, "socket"),
        (subprocess, "Popen"),
    ):
        monkeypatch.setattr(module, name, external)
    return tmp_path / (paper_drill.PREFIX + "test")


def test_two_real_workers_are_isolated_and_repeatable(tmp_path, monkeypatch, capsys):
    paths = []
    execute = paper_drill.execute

    def observed(command, **options):
        assert command[:3] == [sys.executable, "-I", "-B"]
        assert Path(command[3]) == Path(_worker.__file__).resolve()
        assert command[4:] == [["begin"], ["recover"]][len(paths)]
        assert options["environment"] == {"PATH": "/usr/bin:/bin"}
        assert options["payload"] == b""
        assert options["timeout"] == 10 and options["maximum_output"] == 4096
        directory = options["cwd"]
        assert directory.parent == tmp_path and not directory.stat().st_mode & 0o077
        paths.append(directory)
        return execute(command, **options)

    marker = tmp_path / "paper.sqlite"
    marker.write_bytes(b"unrelated state")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(paper_drill, "execute", observed)
    monkeypatch.setenv("APCA_API_KEY_ID", "never-inherit-this-fixture")
    assert cli.main([]) == 0
    first = capsys.readouterr().out
    assert len(paths) == 2 and paths[0] == paths[1] and not paths[0].exists()
    assert list(tmp_path.iterdir()) == [marker]
    assert marker.read_bytes() == b"unrelated state"
    second = subprocess.run(
        [sys.executable, "-m", "signal_foundry.trading.paper_drill"],
        cwd=_worker.ROOT,
        env={"PATH": "/usr/bin:/bin", "APCA_API_KEY_ID": "never-inherit-this-fixture"},
        capture_output=True,
        timeout=25,
        text=True,
        check=True,
    )
    assert first == second.stdout
    assert second.stderr == ""
    assert "never-inherit" not in first and str(tmp_path) not in first
    report = json.loads(first)
    assert report["environment"] == "offline-simulation"
    assert report["fixture_only"] and not report["paper_qualified"]
    assert report["broker_submissions"] == 0
    assert report["before_restart"] == {
        "observed_symbols": 3,
        "stale_clock": "market_clock",
        "stale_preflight": "market_session",
        "unqualified_cycle": "resource_unavailable",
        "acknowledgment": "provider_uncertain",
    }
    result = report["after_restart"]
    assert not result["live_authorized"] and result["paper_sessions_added"] == 0
    assert result["simulated_dispatches"] == result["simulated_acceptances"] == 2
    assert result["missing_lookup"] == "submission_unknown"
    assert result["duplicate_claim"] == "dispatch_conflict"
    assert result["stopped_cycle"] == "paper_disabled"
    assert result["starting_cash_usd"] == "1000.00"
    assert [
        (
            row["side"],
            row["state"],
            row["average_usd"],
            row["cash_usd"],
            row["held_shares"],
        )
        for row in result["balances"]
    ] == [
        ("buy", "partially_filled", "24.98", "975.02", "1"),
        ("buy", "filled", "24.99", "950.02", "2"),
        ("sell", "filled", "24.97", "999.96", "0"),
    ]


def test_persisted_claim_precedes_lost_ack_and_survives_restart(state):
    phase(state, "begin")
    assert not list(state.rglob("paper.sqlite"))
    assert not list(state.rglob("qualification.json"))
    for path in state.rglob("*.sqlite"):
        assert not path.stat().st_mode & 0o077
    with (
        closing(DrillJournal(state / "client")) as client,
        closing(DrillJournal(state / "gate")) as gate,
        closing(DrillJournal(state / "venue")) as log,
    ):
        assert not client.get("config")["enabled"] and not client.get("observed_dates")
        assert gate.get("stopped") and gate.get("config")["enabled"]
        assert not gate.order_keys() and gate.get("qualification_identity") is None
        assert client.order_keys() == ["order/drill-buy"]
        pending = client.get("order/drill-buy")
        assert pending == {
            "intent": BUY.wire(),
            "fixture_only": True,
            "order": None,
            "dispatch_started": True,
        }
        assert client.get("state") == "reconciliation_required"
        assert log.get("stage") == "unconfirmed"
        venue = Venue(log)
        with pytest.raises(FoundryError, match="drill_repeat"):
            _worker._simulate(client, venue, BUY)
        with pytest.raises(FoundryError, match="drill_order"):
            alpaca.Alpaca(venue).submit(BUY)
        with pytest.raises(FoundryError, match="drill_route"):
            venue.request("paper", "DELETE", "/v2/orders")
        assert client.get("order/drill-buy") == pending
    phase(state, "recover")
    with (
        closing(DrillJournal(state / "client")) as client,
        closing(DrillJournal(state / "venue")) as log,
    ):
        assert client.get("stopped")
        events = client.audit()["events"]
        assert [
            e["payload"]["key"] for e in events if e["kind"] == "dispatch_started"
        ] == ["order/drill-buy", "order/drill-sell"]
        reconciled = [
            e["payload"]["value"] for e in events if e["kind"] == "reconciliation"
        ]
        assert [row["cash"] for row in reconciled] == [
            "975.02",
            "975.02",
            "950.02",
            "950.02",
            "999.96",
            "999.96",
        ]
        assert not reconciled[-1]["positions"]
        broker = alpaca.Alpaca(Venue(log))
        assert broker.lookup(SELL.client_order_id).filled_quantity == 2
        assert broker.lookup(BUY.client_order_id).average_price == Decimal("24.99")
    with pytest.raises(FoundryError, match="drill_receipt"):
        phase(state, "recover")
    with pytest.raises(FoundryError, match="drill_used"):
        phase(state, "begin")


@pytest.mark.parametrize(
    ("statement", "error"),
    [
        (("975.03", 1), "drill_balance"),
        (("975.04", 1), "account_divergence"),
        (("975.02", 2), "account_divergence"),
    ],
)
def test_one_cent_or_inventory_break_stops_before_exit(
    state, monkeypatch, statement, error
):
    phase(state, "begin")
    monkeypatch.setitem(_venue._STATEMENTS, "partial", statement)
    with pytest.raises(FoundryError, match=error):
        phase(state, "recover")
    with closing(DrillJournal(state / "client")) as client:
        assert client.order_keys() == ["order/drill-buy"]


def test_a_one_cent_average_price_error_aborts_even_if_statement_balances(
    state, monkeypatch
):
    phase(state, "begin")
    receipt = _venue._receipt

    def wrong_price(intent, quantity, average):
        return receipt(intent, quantity, "24.99")

    monkeypatch.setattr(_venue, "_receipt", wrong_price)
    with pytest.raises(FoundryError, match="drill_fills"):
        phase(state, "recover")


def test_missing_quote_cannot_pass_the_synthetic_feed_check(state, monkeypatch):
    request = Venue.request

    def empty_book(self, host, method, path, **kwargs):
        if path == "/v2/stocks/quotes/latest":
            return {"quotes": {}}
        return request(self, host, method, path, **kwargs)

    monkeypatch.setattr(Venue, "request", empty_book)
    with pytest.raises(FoundryError, match="drill_market"):
        phase(state, "begin")


def test_missing_lookup_must_retain_the_original_intent(state, monkeypatch):
    phase(state, "begin")

    def broken_lookup(self):
        self.journal.set("order/drill-buy", None, kind="test_fault")
        raise FoundryError("submission_unknown", "Simulated failed lookup")

    monkeypatch.setattr(engine.Engine, "reconcile", broken_lookup)
    with pytest.raises(FoundryError, match="drill_receipt"):
        phase(state, "recover")


def test_refusal_must_match_the_expected_gate_and_leave_no_state(state, monkeypatch):
    with pytest.raises(FoundryError, match="drill_admission"):
        _worker._refusal(lambda: None, "missing")
    with pytest.raises(FoundryError, match="drill_invocation"):
        _worker._refusal(lambda: phase(state, "live"), "paper_disabled")

    def writes_on_refusal(self, symbol):
        self.journal.set("baseline", {"unexpected": True}, kind="test_fault")
        raise FoundryError("resource_unavailable", "Simulated refusal")

    monkeypatch.setattr(engine.Engine, "cycle", writes_on_refusal)
    with pytest.raises(FoundryError, match="drill_admission"):
        phase(state, "begin")


@pytest.mark.parametrize("event", ["socket.connect", "subprocess.Popen", "os.system"])
def test_worker_external_access_tripwire(event):
    _worker._offline("sqlite3.connect", ())
    with pytest.raises(FoundryError, match="drill_offline"):
        _worker._offline(event, ())


def test_arguments_and_unverified_worker_output_never_publish_results(
    monkeypatch, capsys
):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--paper-config", "anything"])
    assert exc.value.code == 2
    capsys.readouterr()
    monkeypatch.setattr(
        paper_drill,
        "execute",
        lambda *args, **kwargs: encode({"live_authorized": True}),
    )
    assert cli.main([]) == 1
    output = capsys.readouterr()
    assert not output.out and "drill_invalid" in output.err

    def timeout(*args, **kwargs):
        raise FoundryError("worker_timeout", "private diagnostic")

    monkeypatch.setattr(paper_drill, "execute", timeout)
    assert cli.main([]) == 1
    output = capsys.readouterr()
    assert not output.out and "worker_timeout" in output.err
    assert "private diagnostic" not in output.err
