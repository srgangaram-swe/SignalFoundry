"""Slow, successful lookups must not age every new sale out of its claim.

Only the fixture's clock moves. No provider or credential is involved.
"""

from datetime import timedelta
from decimal import Decimal as D

import pytest

from signal_foundry.trading import crypto_runner as runner
from tests import test_crypto_runner as fixture
from tests.test_crypto_liability import _ten

PAIR = "AAA/USD"


def _holding(folder, monkeypatch, capital, count):
    w = _ten(folder, monkeypatch, capital)
    e = w.exchange
    w.step(2)
    assert w.ledger.waiting() is None and w.value(PAIR) > 1
    e.lose = "before"
    for _ in range(count * 15 + 10):
        w.step()
        if not w.ledger.waiting() and len(w.ledger.lost()) == count:
            break
    e.lose = None
    missing = {ticket.order.client for ticket in w.ledger.lost()}
    assert len(missing) == count and not missing.intersection(e.orders)
    assert len(e.sent) == 1 + count and not w.ledger.waiting()
    return w, missing


def _leave(w, reason):
    if reason == "exit":
        runner.ask(w.ledger, fixture.OWNER, "exit", w.now)
    elif reason == "weekly":
        w.now = fixture.START + timedelta(days=7)
        w.shares = dict.fromkeys(w.shares, 0.0)
    else:
        assert reason == "loss"
        # First establish a peak. The return to the original price crosses the trigger.
        runner.ask(w.ledger, fixture.OWNER, "pause", w.now)
        w.exchange.price[PAIR] = D(340)
        w.step(3)
        assert D(w.ledger.state().high) > D("1.20") * w.ledger.campaign.capital
        w.exchange.price[PAIR] = D(100)
    w.restart()


@pytest.mark.parametrize(
    "reason,capital,count,seconds",
    [
        ("exit", 100, 4, 4),
        ("loss", 100, 4, 4),
        ("weekly", 100, 4, 4),
        ("exit", 500, 4, 4),
        ("exit", 100, 5, 3),
        ("exit", 100, 4, 3),
        ("exit", 100, 3, 4),
    ],
)
def test_missing_orders_cannot_postpone_a_fresh_sale_forever(
    tmp_path, monkeypatch, reason, capital, count, seconds
):
    w, missing = _holding(tmp_path, monkeypatch, capital, count)
    _leave(w, reason)
    e = w.exchange
    before = len(e.sent)
    prior_find, prior_view, prior_submit = e.find, e.view, e.submit
    observed = set()
    starts = []
    ages = []

    def lookup(client):
        result = prior_find(client)
        if client in missing:
            assert result is None
            observed.add(client)
            w.now += timedelta(seconds=seconds)
        return result

    def view(pairs):
        starts.append(w.now)
        return prior_view(pairs)

    def submit(order, claim):
        assert order.side == "sell" and order.pair == PAIR

        def durable():
            claim()
            ages.append(w.now - starts[-1])

        return prior_submit(order, durable)

    e.find, e.view, e.submit = lookup, view, submit
    for _ in range(6):
        wait = w.runner.step()
        w.now += timedelta(seconds=wait)
        if len(e.sent) > before:
            break
    assert observed == missing and {k.order.client for k in w.ledger.lost()} == missing
    if reason != "weekly":
        assert reason in w.holds
    assert (
        len(e.sent) == before + 1
    ), "no exit despite a responsive exchange and consistent readings"
    assert len(ages) == 1 and timedelta() <= ages[0] < timedelta(seconds=15)
    assert w.sold(PAIR)


def test_slow_account_read_still_expires_before_sale(tmp_path, monkeypatch):
    w, _ = _holding(tmp_path, monkeypatch, 100, 1)
    _leave(w, "exit")
    e = w.exchange
    before = len(e.sent)
    prior = e.view

    def delayed(pairs):
        # A response may be valid by itself while the batch took too long.
        w.now += timedelta(seconds=16)
        return prior(pairs)

    e.view = delayed
    for _ in range(3):
        wait = w.runner.step()
        w.now += timedelta(seconds=wait)
    assert len(e.sent) == before and not w.ledger.waiting()
    e.view = prior
    w.step(2)
    assert w.sold(PAIR)
