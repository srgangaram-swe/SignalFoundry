"""Independent, artificial response tests for the crypto paper controller.

No feed, provider, market, user secrets, account, network, or external application.
Run from the corresponding reviewed source copy with external calls blocked.
"""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D

import pytest

from signal_foundry.trading.crypto_desk import status
from signal_foundry.trading.crypto_runner import ask
from tests import test_crypto_runner as fixture

AAA, BBB = "AAA/USD", "BBB/USD"


def _unseen(w):
    w.exchange.lose = "before"
    w.step()
    w.exchange.lose = None
    original = w.exchange.sent[-1]
    assert original.pair == AAA and original.side == "buy"
    for _ in range(16):
        if not w.ledger.waiting():
            break
        w.step()
    return original


@pytest.mark.parametrize("phase", ["separate", "overlap", "both-absent"])
@pytest.mark.parametrize("restart", [False, True])
def test_account_reports_two_valid_fills_before_next_observation(
    tmp_path, phase, restart
):
    """Only one fill per coin. Both reports remain valid, terminal and available.

    A controller that blocks B until A is settled can take the one-fill path.
    A controller that permits B must account for both. Never sell more than
    confirmed, submit a second buy, or assume an empty book means a flat account.
    """
    w = fixture.World(tmp_path)
    first = _unseen(w)
    if phase == "separate":
        w.exchange.arrive(first)
        w.step()
    if phase == "both-absent":
        w.exchange.lose = "before"
    w.step()
    w.exchange.lose = None
    if len(w.exchange.sent) > 1:
        second = w.exchange.sent[1]
        assert second.pair == BBB and second.side == "buy"
        if phase == "both-absent":
            for _ in range(16):
                if not w.ledger.waiting():
                    break
                w.step()
            w.exchange.arrive(second)
    if phase != "separate":
        w.exchange.arrive(first)
    if restart:
        w.restart()
    assert w.value(AAA) > 49
    ask(w.ledger, fixture.OWNER, "exit", w.now)
    # Ordinary elapsed time and no gap between steps.
    for _ in range(16):
        w.step()
        if w.sold(AAA) and w.sold(BBB) and not w.ledger.waiting():
            break
    assert "exit" in w.holds
    assert w.sold(AAA) and w.sold(BBB)
    assert not w.ledger.waiting()
    assert status(w.ledger, w.now)["orders_never_found"] == 0
    buys = [o.pair for o in w.exchange.sent if o.side == "buy"]
    assert buys in ([AAA], [AAA, BBB])
    assert all(
        w.ledger.state().coins[p].held().quantity == w.exchange.held[p]
        for p in (AAA, BBB)
    )


def test_cancel_at_zero_has_no_balance_delta(tmp_path):
    w = fixture.World(tmp_path)
    w.shares["BBBUSDT"] = 0.0
    order = _unseen(w)
    w.exchange.share = D(0)
    w.exchange.arrive(order)
    w.exchange.share = None
    ask(w.ledger, fixture.OWNER, "exit", w.now)
    w.step(8)
    assert w.exchange.sent == [order]
    assert w.ledger.waiting() is None
    assert status(w.ledger, w.now)["orders_never_found"] == 0
    ((state, filled),) = w.rows("SELECT result,filled FROM orders")
    assert state == "done" and D(filled) == 0


@pytest.mark.parametrize("high", [False, True], ids=["low", "high"])
@pytest.mark.parametrize("kind", ["before", "during", "restart", "fresh", "minute"])
def test_compare_observed_source_times_not_request_times(tmp_path, high, kind):
    """A quote created during a request can be older than its response.

    A repeated timestamp before 60s must not confirm a high or low even
    across restart. Distinct observations and the 60s policy are controls.
    """
    w = fixture.World(tmp_path)
    w.shares["BBBUSDT"] = 0.0
    if high:
        w.step()
        assert w.ledger.waiting()
    else:
        w.step(4)
        w.exchange.price[AAA] = D(300)
        w.step(2)
        assert D(w.ledger.state().high) > 590
    original = w.exchange.view
    start = w.now
    timestamp = start + timedelta(milliseconds=-20 if kind == "before" else 400)
    readings = []

    def view(pairs):
        i = len(readings)
        if i == 0:
            w.now += timedelta(milliseconds=500)
        v = original(pairs)
        c = v.coins[AAA]
        if i < 2:
            bid = D(300 if high else 100)
            stamp = w.now if i and kind == "fresh" else timestamp
            c = replace(c, bid=bid, ask=bid * D("1.001"), quoted_at=stamp)
        assert c.quoted_at <= v.at
        readings.append(c.quoted_at)
        return replace(v, coins={**v.coins, AAA: c})

    w.exchange.view = view
    for i in range(4 if high else 2):
        if i == 1:
            if kind == "minute":
                w.now = start + timedelta(seconds=60)
            if kind == "restart":
                w.restart()
            assert (w.now - start).total_seconds() == (
                60 if kind == "minute" else (1.5 if high else 10.5)
            )
        wait = w.runner.step()
        w.now += timedelta(seconds=wait)
    assert (readings[0] != readings[1]) == (kind == "fresh")
    confirmed = kind in ("fresh", "minute")
    assert ("loss" in w.holds) == confirmed
    assert any(o.side == "sell" for o in w.exchange.sent) == confirmed
