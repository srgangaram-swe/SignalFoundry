"""Check dispatch races and contradictory reports against a local exchange."""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D

import pytest

from signal_foundry.trading import crypto_book as book
from signal_foundry.trading.control.state import FROZEN
from signal_foundry.trading.crypto_runner import ask
from tests.test_crypto_runner import OWNER, START, World

AAA, BBB = "AAA/USD", "BBB/USD"
SECOND = timedelta(seconds=1)


@pytest.fixture
def market(tmp_path):
    return World(tmp_path)


def _uncertain(market):
    market.exchange.lose = "before"
    for _ in range(4):
        market.step()
        if market.exchange.sent:
            break
    market.exchange.lose = None
    assert market.ledger.waiting()
    assert len(market.exchange.sent) == 1
    return market.exchange.sent[0]


@pytest.mark.parametrize("outage", [False, True])
def test_ambiguous_purchase_cannot_be_replaced_by_a_new_name(market, outage):
    order = _uncertain(market)
    if outage:
        market.exchange.down = True
        market.now += timedelta(hours=3)
        market.step()
        market.exchange.down = False
        market.restart()
    else:
        market.now += timedelta(seconds=119)
    market.step(5)
    # It may be written off after several looks, but never bought again that week.
    market.exchange.arrive(order)
    market.step(80)
    assert market.holds & FROZEN or market.value(order.pair) > 0
    purchases = [o for o in market.exchange.sent if o.pair == order.pair]
    assert purchases == [order]


def test_mismatched_report_cannot_authorize_cancel(market):
    o = _uncertain(market)
    foreign = replace(o, pair=BBB)
    market.exchange.orders[o.client] = book.Fill(foreign, False, D(0), D(0), "not-ours")
    canceled = []
    market.exchange.cancel = canceled.append
    market.now += timedelta(seconds=40)
    market.step()
    assert canceled == []
    assert market.holds & FROZEN


@pytest.mark.parametrize("field", ["pair", "side", "quantity", "limit"])
def test_wrong_terminal_report_stops_now(market, field):
    o = _uncertain(market)
    changes = dict(pair=BBB, side="sell", quantity=o.quantity + 1, limit=o.limit + 1)
    wrong = replace(o, **{field: changes[field]})
    market.exchange.orders[o.client] = book.Fill(wrong, True, D(0), D(0), "not-ours")
    market.step()
    assert market.holds & FROZEN
    assert len(market.exchange.sent) == 1


def test_monday_cutoff_is_checked_at_claim(market):
    market.now = START + timedelta(days=1) - SECOND
    submit = market.exchange.submit

    def late(order, claim):
        market.now += 2 * SECOND
        submit(order, claim)

    market.exchange.submit = late
    market.step()
    assert not market.exchange.sent
    assert not market.ledger.waiting()


def test_check_age_again_at_claim(market):
    read, send = market.exchange.view, market.exchange.submit

    def last_moment(pairs):
        v = read(pairs)
        old = market.now - book.QUOTE_AGE + SECOND
        return replace(
            v, coins={k: replace(c, quoted_at=old) for k, c in v.coins.items()}
        )

    def after_delay(order, claim):
        market.now += 3 * SECOND
        send(order, claim)

    market.exchange.view = last_moment
    market.exchange.submit = after_delay
    market.step()
    assert not market.exchange.sent
    assert not market.ledger.waiting()


def test_freeze_before_claim_is_absorbing(market):
    send = market.exchange.submit

    def stopped(order, claim):
        ask(market.ledger, OWNER, "freeze", market.now)
        send(order, claim)

    market.exchange.submit = stopped
    market.step()
    market.restart()
    market.step()
    assert "freeze" in market.holds
    assert not market.exchange.sent


def test_reconciliation_includes_the_high(market):
    market.step()
    assert market.ledger.waiting()
    market.exchange.price[AAA] = D(300)
    market.step()
    assert not market.ledger.waiting()
    market.step()  # A high counts once two separate readings show it.
    state = market.ledger.state()
    cash = (
        D(market.ledger.campaign.capital) + market.exchange.cash - D(state.start_cash)
    )
    total = cash + sum(market.value(k) for k in market.exchange.held)
    assert D(state.high) >= total
    market.exchange.price[AAA] = D(100)
    before = len(market.exchange.sent)
    market.step(12)
    assert "loss" in market.holds
    assert all(o.side != "buy" for o in market.exchange.sent[before:])


@pytest.mark.parametrize("quiet", [False, True])
def test_owner_exit_can_reduce_separately_proved_exposure(market, quiet):
    market.step(7)
    market.exchange.price[AAA] = D(300)
    market.step(2)
    market.exchange.price[AAA] = D(100)
    market.step()
    ask(market.ledger, OWNER, "exit", market.now)
    if quiet:
        read = market.exchange.view

        def no_bbb(pairs):
            view = read(pairs)
            dark = replace(view.coins[BBB], bid=None, ask=None, quoted_at=None)
            return replace(view, coins={**view.coins, BBB: dark})

        market.exchange.view = no_bbb
    market.step(6)
    assert market.sold(AAA)
    if quiet:
        assert market.value(BBB) > 1


@pytest.mark.parametrize("price", [D(110), D(200), D(1200)])
def test_new_order_cannot_outgrow_its_dollar_slot(market, price):
    ask(market.ledger, OWNER, "pause", market.now)
    market.step()
    assert not market.exchange.sent
    market.exchange.price[AAA] = price
    ask(market.ledger, OWNER, "resume", market.now)
    market.step()
    budget = D(market.ledger.campaign.capital) / 10
    for order in market.exchange.sent:
        if order.side == "buy":
            assert order.quantity * order.limit <= budget


def test_full_buy_at_minimum_must_have_viable_net_exit(market):
    """A known fee alone must not strand a full fill below the sell minimum."""
    market.shares["BBBUSDT"] = 0.0
    read = market.exchange.view

    def exact_minimum(pairs):
        v = read(pairs)
        coin = replace(
            v.coins[AAA],
            ask=D(100),
            minimum=D("0.5"),
            increment=D("0.0001"),
            price_increment=D("0.01"),
        )
        return replace(v, coins={**v.coins, AAA: coin})

    market.exchange.view = exact_minimum
    market.step(4)
    ask(market.ledger, OWNER, "exit", market.now)
    market.step(6)
    assert market.value(AAA) < D("0.01")


def test_unexplained_cent_without_trade_refused(market):
    view = market.exchange.view(market.ledger.campaign.pairs)
    baseline = market.ledger.state().book()
    for diff in (D("-0.01"), D("0.01")):
        changed = replace(view, cash=view.cash + diff)
        assert book.settle(baseline, changed) is None
