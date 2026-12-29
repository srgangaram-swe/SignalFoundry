"""Recompute simulated fills and exercise the first invalid risk boundary."""

from decimal import Decimal

import numpy as np
import pytest

from signal_foundry.trading.policy_lab.contracts import _audit_trial, _paired
from signal_foundry.trading.policy_lab.ledger import ZERO, Book
from signal_foundry.trading.policy_lab.plan import ARRIVALS


def trade(*, buy=21.0, sell=22.0, low=20.0, method="bag", delay=0):
    d = np.full((390, 5), float(buy))
    start = ARRIVALS[0]
    d[start + delay, 0] = buy
    d[start + delay, 2] = low
    d[start + 30, 0] = sell
    b = Book(method, [ZERO])
    b.place(0, "AAA", d, delay)
    _audit_trial(b.report(), 1, ("AAA",))
    return b, d


def test_cents_and_notional_boundaries():
    book, _ = trade(buy=99.0, sell=100.0, low=98.0)
    r = book.report()
    assert r.totals.net == 0.801
    assert r.totals.exposed == 30 and r.totals.costs == 0.199
    assert r.orders[0].net == r.totals.daily[0]
    for args, problem in [
        ({"buy": 100.0001}, "entry_limit"),
        ({"sell": 101.0}, "exit_limit"),
        ({"buy": np.nan}, "missing_entry"),
        ({"sell": np.nan}, "gap"),
        ({"buy": 50.0, "low": 1.0}, "loss_limit"),
    ]:
        book, day = trade(**args)
        book.place(1, "AAA", day, 0)
        t = book.report()
        assert t.totals is None
        assert [i.problem for i in t.orders] == [problem, "not_run"]
        _audit_trial(t, 1, ("AAA",))
        broken = t.orders[0].model_copy(update={"buy": 17.0, "sell": 17.0, "low": 16.0})
        with pytest.raises(ValueError, match="Problem code"):
            _audit_trial(t.model_copy(update={"orders": (broken,)}), 1, ("AAA",))


def test_loss_threshold_exact_fees_and_gaps_during_delay():
    for low, ok in [(5.03, False), (5.030001, True)]:
        b, _ = trade(buy=30.0, sell=28.0, low=low)
        assert (b.report().totals is not None) is ok
    b = Book("bag_q", [ZERO])
    day = np.full((390, 5), 10.0)
    day[20] = np.nan
    b.place(0, "AAA", day, 4)
    assert b.tickets[0].problem == "gap"
    w = Book("bag_q", [ZERO, ZERO])
    day[20] = 10.0
    day[21] = 30.0
    day[51] = 10.0
    w.place(0, "AAA", day, 0)
    assert w.daily[0] == Decimal("-20.04")
    day[21] = 15.0
    w.place(9, "AAA", day, 0)
    assert w.tickets[-1].problem == "loss_limit" and w.report().totals is None
    _audit_trial(w.report(), 2, ("AAA",))


def test_consistency_of_identical_and_nested_price_windows():
    left = trade()[0].tickets[0]
    right = left.model_copy(update={"delay": 2, "low": 20.5, "buy": 20.5})
    _paired((left, right))
    _paired((right, left))
    absent = left.model_copy(
        update={
            "problem": "missing_entry",
            "buy": None,
            "sell": None,
            "low": None,
            "net": None,
        }
    )
    _paired((left, absent.model_copy(update={"problem": "not_run"})))
    for changed in (
        absent,
        left.model_copy(update={"low": 19.0}),
        left.model_copy(update={"buy": 22.0}),
        right.model_copy(update={"low": 19.0}),
        right.model_copy(update={"sell": 23.0}),
    ):
        with pytest.raises(ValueError):
            _paired((left, changed))


def test_fixed_references_and_intratrade_limits_survive_a_profitable_exit():
    row = trade(buy=99, low=98, sell=100)[0].report()
    for orders in [(), row.orders]:
        mismatched = row.model_copy(update={"method": "passive", "orders": orders})
        with pytest.raises(ValueError, match="Invalid fixed stock reference"):
            _audit_trial(mismatched, 1, ("BBB", "AAA"))
    # A profitable round trip can still exceed the loss limit before it closes.
    altered = row.orders[0].model_copy(update={"low": 1.0})
    with pytest.raises(ValueError, match="Loss check"):
        _audit_trial(row.model_copy(update={"orders": (altered,)}), 1, ("AAA",))
    unresolved = trade(buy=120)[0].report()
    forged = unresolved.orders[0].model_copy(update={"net": 0.0})
    with pytest.raises(ValueError, match="No return"):
        _audit_trial(unresolved.model_copy(update={"orders": (forged,)}), 1, ("AAA",))


def test_unresolved_or_unpaired_trades_cannot_claim_a_result():
    row = trade()[0].report()
    valid = row.orders[0]
    for change in (
        {"method": "cash"},
        {"method": "immediate"},
        {"method": "midpoint"},
        {"totals": None},
        {"orders": (valid, valid)},
        {"totals": row.totals.model_copy(update={"exposed": 29})},
        {"totals": row.totals.model_copy(update={"net": 9})},
    ):
        with pytest.raises(ValueError):
            _audit_trial(row.model_copy(update=change), 1, ("AAA",))
    for change in (
        {"symbol": "ZZZ"},
        {"net": None},
        {"low": 40},
        {"delay": 1},
        {"problem": "exit_limit", "sell": 200},
        {"net": 0},
        {"slot": 10},
    ):
        order = valid.model_copy(update=change)
        with pytest.raises(ValueError):
            _audit_trial(row.model_copy(update={"orders": (order,)}), 1, ("AAA",))
    delayed = valid.model_copy(update={"slot": 1})
    invalid = trade(buy=120)[0].tickets[0]
    with pytest.raises(ValueError, match="Unresolved"):
        _audit_trial(row.model_copy(update={"orders": (invalid, delayed)}), 1, ("AAA",))
