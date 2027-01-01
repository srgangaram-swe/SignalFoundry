"""A missing top-up blocks another purchase. A confirmed position can still exit."""

from datetime import timedelta
from decimal import Decimal

import pytest

from signal_foundry.trading.crypto_runner import ask
from tests.test_crypto_bitcoin import PAIR, Bitcoin
from tests.test_crypto_runner import OWNER, START, World


def _absent_top_up(world, pair):
    """Keep a verified partial fill, lose the next request before it arrives."""
    world.exchange.share = Decimal("0.5")
    world.step()
    world.exchange.share = None
    world.exchange.lose = "before"
    world.step(2)
    world.exchange.lose = None
    world.step(16)
    assert not world.ledger.waiting()
    assert not world.sold(pair)
    (ticket,) = world.ledger.lost()
    assert ticket.order.side == "buy" and ticket.order.pair == pair
    assert ticket.order.client not in world.exchange.orders
    assert len(world.exchange.sent) == 2
    return ticket.order


def _next_day(world, days, target):
    world.now = START + timedelta(days=days, hours=3)
    world.shares = {"BTCUSDT": target}
    world.restart()


@pytest.mark.parametrize("arrival", ["never", "during", "after"])
def test_cash_decision_sells_what_arrived(tmp_path, arrival):
    btc = Bitcoin(tmp_path)
    missing = _absent_top_up(btc, PAIR)
    owned = btc.exchange.held[PAIR]
    _next_day(btc, 1, 0.0)
    for _ in range(8):
        btc.step()
        if btc.ledger.waiting():
            break
    assert btc.ledger.week().goals[PAIR] == 0
    assert btc.sides == ["buy", "buy", "sell"]
    assert btc.exchange.sent[-1].quantity <= owned
    if arrival == "after":
        btc.step(4)
        assert btc.sold(PAIR)
    if arrival != "never":
        btc.exchange.arrive(missing)
    btc.restart()
    btc.step(10)
    assert btc.sold(PAIR) and not btc.ledger.waiting()
    assert btc.sides.count("buy") == 2
    if arrival != "never":
        assert btc.sides.count("sell") == 2
        assert not btc.ledger.lost()
    else:
        _next_day(btc, 2, 1.0)
        btc.step(8)
        assert btc.ledger.week().goals[PAIR] > 0
        assert btc.sides == ["buy", "buy", "sell"]
        assert [item.order for item in btc.ledger.lost()] == [missing]


def test_a_missing_sale_is_still_protected(tmp_path):
    btc = Bitcoin(tmp_path)
    _absent_top_up(btc, PAIR)
    _next_day(btc, 1, 0.0)
    btc.exchange.lose = "before"
    btc.step(25)
    btc.exchange.lose = None
    btc.restart()
    btc.step(8)
    assert btc.sides == ["buy", "buy", "sell"]
    assert [t.order.side for t in btc.ledger.lost()] == ["buy", "sell"]
    assert not btc.sold(PAIR)


def test_freeze_after_partial_fill_allows_neither_side(tmp_path):
    btc = Bitcoin(tmp_path)
    missing = _absent_top_up(btc, PAIR)
    ask(btc.ledger, OWNER, "freeze", btc.now)
    _next_day(btc, 1, 0.0)
    btc.exchange.arrive(missing)
    btc.step(9)
    assert btc.sides == ["buy", "buy"] and "freeze" in btc.holds


def test_weekly_partial_reduction_never_reuses_missing_budget(tmp_path):
    world = World(tmp_path)
    world.shares["BBBUSDT"] = 0.0
    missing = _absent_top_up(world, "AAA/USD")
    world.now = START + timedelta(days=7, hours=3)
    world.shares.update(AAAUSDT=0.02, BBBUSDT=0.05)
    world.restart()
    world.step(12)
    assert [o.side for o in world.exchange.sent[:3]] == ["buy", "buy", "sell"]
    assert Decimal("9.8") <= world.value("AAA/USD") <= Decimal("10.1")
    assert world.value("BBB/USD") > 20
    world.now += timedelta(days=7)
    world.shares.update(AAAUSDT=0.1)
    world.restart()
    world.step(12)
    assert [item.order for item in world.ledger.lost()] == [missing]
    assert (
        sum(o.side == "buy" and o.pair == "AAA/USD" for o in world.exchange.sent) == 2
    )
