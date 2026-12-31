"""Transaction boundaries, exact consent and recovery with no broker access."""

import io
import sys
from contextlib import closing
from datetime import timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from signal_foundry.boundary import FoundryError
from signal_foundry.capital import desk
from signal_foundry.capital.desk import (
    Book,
    Execution,
    now,
    place,
    progress,
    reconcile,
    settled,
)
from signal_foundry.capital.drill import Drill, SimulatedVenue, exercise, synthetic
from signal_foundry.capital.ticket import (
    Mandate,
    Ticket,
    admission,
    consent,
    digest,
    prepare,
)
from signal_foundry.cli import main


class Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def station(tmp_path):
    with closing(Book(tmp_path)) as book, closing(SimulatedVenue(tmp_path)) as venue:
        mandate = synthetic()
        yield book, mandate, Drill(venue, mandate, "filled")


def test_only_exact_local_consent_with_an_individual_nonce(station, monkeypatch):
    _, m, venue = station
    s = venue.snapshot()
    first = prepare(m, s, "buy", now())
    second = prepare(m, s, "buy", now())
    assert first.intent.client_order_id != second.intent.client_order_id
    assert first.phrase().startswith("DRILL BUY 1 DEMO 25.00 ")
    monkeypatch.setattr(sys, "stderr", Terminal())
    monkeypatch.setattr(sys, "stdin", io.StringIO(first.phrase() + "\n"))
    with pytest.raises(FoundryError, match="terminal_required"):
        consent(first)
    for value in [
        "",
        "\n",
        "y\n",
        first.phrase(),
        second.phrase() + "\n",
        "é\n",
        "x" * 200,
    ]:
        monkeypatch.setattr(sys, "stdin", Terminal(value))
        with pytest.raises(FoundryError, match="confirmation_refused"):
            consent(first)
    monkeypatch.setattr(sys, "stdin", Terminal(first.phrase() + "\n"))
    assert consent(first) == first.identity
    assert "SIMULATION ONLY" in sys.stderr.getvalue()
    with pytest.raises(FoundryError, match="capital_binding"):
        first.current(synthetic(), now())
    with pytest.raises(FoundryError, match="ticket_expired"):
        first.current(m, first.expires)
    with pytest.raises(FoundryError, match="capital_expired"):
        m.current(m.expires)


def test_mandate_and_ticket_invariants(station):
    _, m, venue = station
    for change in [
        {"cap": "1001"},
        {"cap": "10.001"},
        {"cap": "0"},
        {"approval": m.account},
        {"review": "0" * 64},
        {"checklist": digest("wrong")},
        {"symbol": "OTHER"},
        {"high_water": "99"},
        {"start_equity": "99"},
        {"expires": m.allowed_from},
        {"expires": m.allowed_from + timedelta(hours=8, seconds=1)},
    ]:
        with pytest.raises(ValidationError):
            Mandate.model_validate({**m.wire(), **change})
    t = prepare(m, venue.snapshot(), "buy", now())
    for update in [
        {"expires": t.issued},
        {"environment": "alpaca-live"},
        {"intent": {**t.intent.wire(), "quantity": "2"}},
        {"intent": {**t.intent.wire(), "limit_price": "101"}},
    ]:
        with pytest.raises(ValidationError):
            Ticket.model_validate({**t.wire(), **update})


def test_risk_checks_apply_to_both_observations(station):
    _, m, venue = station
    s = venue.snapshot()
    when = now()
    price = Decimal(25)
    scenarios = [
        ("binding", {"environment": "alpaca-live"}),
        ("binding", {"symbol": "OTHER"}),
        ("restricted", {"open_orders": 1}),
        ("restricted", {"tradable": False}),
        ("market", {"clock": s.clock.model_copy(update={"is_open": False})}),
        (
            "market",
            {
                "clock": s.clock.model_copy(
                    update={"next_close": when + timedelta(minutes=10)}
                )
            },
        ),
    ]
    for reason, updates in [
        ("funds", {"cash": price}),
        ("funds", {"buying_power": price}),
        ("loss", {"equity": Decimal("180")}),
        ("restricted", {"blocked": True}),
        ("binding", {"digest": digest("other")}),
        ("stale", {"observed_at": when - timedelta(seconds=10)}),
    ]:
        scenarios.append((reason, {"account": s.account.model_copy(update=updates)}))
    for reason, updates in [
        ("stale", {"at": when + timedelta(seconds=1)}),
        ("stale", {"at": when - timedelta(seconds=5)}),
        ("spread", {"bid": Decimal(24)}),
        ("spread", {"ask_size": Decimal(0)}),
        ("spread", {"bid": price}),
    ]:
        scenarios.append((reason, {"quote": s.quote.model_copy(update=updates)}))
    for reason, updates in scenarios:
        with pytest.raises(FoundryError, match="capital_" + reason):
            admission(m, s.model_copy(update=updates), "buy", price, when)
    for value, error in [("25.001", "price"), ("100.01", "price"), ("24.98", "moved")]:
        with pytest.raises(FoundryError, match="capital_" + error):
            admission(m, s, "buy", Decimal(value), when)
    with pytest.raises(FoundryError, match="capital_limit"):
        admission(m.model_copy(update={"cap": Decimal(100)}), s, "buy", price, when)
    with pytest.raises(FoundryError, match="capital_position"):
        admission(m, s, "sell", price, when)


def test_two_separate_confirmations_and_exact_receipt_recovery(tmp_path, monkeypatch):
    authorized = []

    def approve(ticket):
        authorized.append(ticket)
        return ticket.identity

    monkeypatch.setattr(desk, "consent", approve)
    assert not exercise(tmp_path, "begin", "filled")["orders"]
    with pytest.raises(FoundryError, match="drill_used"):
        exercise(tmp_path, "begin", "partial")
    with pytest.raises(FoundryError, match="manual_empty"):
        exercise(tmp_path, "reconcile")
    for side, shares in [("buy", 1), ("sell", 0)]:
        pending = exercise(tmp_path, "confirm")
        assert not pending["live_authorized"] and pending["realized_usd"] is None
        assert pending["orders"][-1]["side"] == side
        with pytest.raises(FoundryError, match="manual_break|manual_complete"):
            exercise(tmp_path, "confirm")
        result = exercise(tmp_path, "reconcile")
        assert Decimal(result["reconciled_shares"]) == shares
        assert result == exercise(tmp_path, "reconcile")
    assert Decimal(result["realized_usd"]) == Decimal("-0.01")
    assert len(authorized) == 2 and authorized[0].identity != authorized[1].identity
    assert exercise(tmp_path, "stop") == exercise(tmp_path, "stop")
    with pytest.raises(FoundryError, match="manual_stop"):
        exercise(tmp_path, "confirm")
    audit = exercise(tmp_path, "audit")
    assert [e["kind"] for e in audit["events"]].count("manual_dispatch") == 2
    assert audit["events"][-1]["kind"] == "stop"
    assert not audit["live_authorized"]


@pytest.mark.parametrize(
    "scenario,failure,lookup",
    [
        ("lost-ack", "drill_uncertain", None),
        ("outage", "drill_outage", "manual_unknown"),
        ("partial", None, "manual_break"),
        ("rejected", None, None),
    ],
)
def test_no_resubmission_after_restart(
    tmp_path, monkeypatch, scenario, failure, lookup
):
    monkeypatch.setattr(desk, "consent", lambda t: t.identity)
    exercise(tmp_path, "begin", scenario)
    if failure:
        with pytest.raises(FoundryError, match=failure):
            exercise(tmp_path, "confirm")
        assert exercise(tmp_path, "status")["orders"][0]["state"] == "unknown"
    else:
        exercise(tmp_path, "confirm")
    with pytest.raises(FoundryError, match="manual_break"):
        exercise(tmp_path, "confirm")
    exercise(tmp_path, "stop")
    if lookup:
        with pytest.raises(FoundryError, match=lookup):
            exercise(tmp_path, "reconcile")
        assert exercise(tmp_path, "status")["reconciled_shares"] is None
    else:
        record = exercise(tmp_path, "reconcile")
        assert record["stopped"] and record["orders"][0]["reconciled"]
        assert int(record["reconciled_shares"]) == int(scenario == "lost-ack")
    audit = exercise(tmp_path, "audit")
    assert sum(e["kind"] == "manual_dispatch" for e in audit["events"]) == 1


def test_stop_while_confirming_and_foreign_confirmation(station, monkeypatch):
    book, m, venue = station
    monkeypatch.setattr(desk, "consent", lambda t: t.mandate)
    with pytest.raises(FoundryError, match="manual_conflict"):
        place(book, m, venue)

    def stop(ticket):
        book.stop()
        return ticket.identity

    monkeypatch.setattr(desk, "consent", stop)
    with pytest.raises(FoundryError, match="manual_stop"):
        place(book, m, venue)
    assert not book.status()["orders"]
    with pytest.raises(FoundryError, match="capital_binding"):
        book.open(synthetic())


def test_a_missing_state_slot_cannot_reopen_an_order(station, monkeypatch):
    book, m, venue = station
    monkeypatch.setattr(desk, "consent", lambda t: t.identity)
    t = place(book, m, venue)
    result = venue.lookup(t)
    assert result and result.state == "filled"
    with pytest.raises(FoundryError, match="manual_break"):
        book.observe(t, result.model_copy(update={"broker_id": "a" * 36}))
    reconcile(book, m, venue)
    book.connection.execute("DELETE FROM state WHERE key='buy'")
    with pytest.raises(FoundryError, match="manual_corrupt"):
        place(book, m, venue)
    assert venue.lookup(t) == result


def test_reject_receipt_regression_and_unsupported_cash_adjustment(
    station, monkeypatch
):
    book, m, venue = station
    monkeypatch.setattr(desk, "consent", lambda t: t.identity)
    t = place(book, m, venue)
    receipt = venue.lookup(t)
    before = book.entry("buy").before
    partial = receipt.model_copy(
        update={"state": "partially_filled", "filled_quantity": Decimal("0.5")}
    )
    assert progress(partial, receipt)
    assert not progress(
        partial, partial.model_copy(update={"average_price": Decimal(24)})
    )
    assert not progress(receipt, partial)
    assert not progress(
        receipt, receipt.model_copy(update={"average_price": Decimal(24)})
    )
    execution = Execution(before=before, ticket=t)
    snapshot = venue.snapshot()
    assert not settled(execution, partial, snapshot.account)
    assert not settled(
        execution, receipt.model_copy(update={"state": "rejected"}), snapshot.account
    )
    assert settled(execution, receipt, snapshot.account)
    with pytest.raises(FoundryError, match="manual_break"):
        book.observe(
            t,
            receipt,
            account=snapshot.account.model_copy(update={"cash": Decimal(171)}),
        )


def test_second_reader_detects_stop_and_ledger_drift(tmp_path, station, monkeypatch):
    book, m, venue = station
    monkeypatch.setattr(desk, "consent", lambda t: t.identity)
    with book.exclusive(), closing(Book(tmp_path)) as other:
        with pytest.raises(FoundryError, match="paper_busy"):
            place(other, m, venue)
    clean = venue.snapshot
    calls = 0

    def moved():
        nonlocal calls
        s = clean()
        calls += 1
        if calls == 1:
            return s
        return s.model_copy(
            update={"account": s.account.model_copy(update={"cash": Decimal(199)})}
        )

    monkeypatch.setattr(venue, "snapshot", moved)
    with pytest.raises(FoundryError, match="manual_break"):
        place(book, m, venue)
    assert book.status()["orders"] == []


def test_cli_isolated_drill(tmp_path, capsys):
    base = ["--state", str(tmp_path)]
    with pytest.raises(FoundryError, match="drill_missing"):
        exercise(tmp_path, "status")
    assert main([*base, "drill", "begin", "--scenario", "filled"]) == 0
    assert '"live_authorized":false' in capsys.readouterr().out
    assert main([*base, "drill", "status"]) == 0
    assert main([*base, "drill", "stop"]) == 0
    with pytest.raises(FoundryError, match="drill_operation"):
        exercise(tmp_path, "invalid")
