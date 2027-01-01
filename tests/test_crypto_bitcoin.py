"""The daily Bitcoin rule: what it decides, and how the runner carries it out."""

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D

import pytest
from pydantic import ValidationError

from signal_foundry.trading.crypto_runner import MISSED_DAY, Campaign, Ledger, ask
from signal_foundry.trading.crypto_trend import CLOSES, bitcoin_share
from tests.test_crypto_runner import (  # noqa: F401
    ACCOUNT,
    OWNER,
    START,
    Exchange,
    World,
    quick,
)

PAIR = "BTC/USD"
DAY = timedelta(days=1)


def campaign(**change):
    record = {
        "account": ACCOUNT,
        "code": "c" * 64,
        "approved": "invented",
        "rule": "bitcoin-daily",
        "year": 2027,
        "coins": ("BTCUSDT",),
        "start": START.date(),
        "days": 42,
        "capital": 1000,
        "loss_pct": 15,
        **change,
    }
    return Campaign(**record)


class Bitcoin(World):
    def __init__(self, folder, **change):
        super().__init__(folder)
        self.exchange = Exchange(lambda: self.now)
        self.exchange.held, self.exchange.price = {PAIR: D(0)}, {PAIR: D(50_000)}
        self.shares = {"BTCUSDT": 1.0}
        (folder / "ledger.sqlite").unlink()
        plan = campaign(**change)
        view = self.exchange.view(plan.pairs)
        self.ledger = Ledger.create(folder / "ledger.sqlite", plan, view, self.now)
        self.restart()

    def until(self, then):
        while self.now < then:
            self.step()

    @property
    def sides(self):
        return [order.side for order in self.exchange.sent]


@pytest.fixture
def btc(tmp_path):
    return Bitcoin(tmp_path)


def test_it_puts_almost_all_the_money_in_and_never_more(btc):
    btc.step(20)
    paid = 100_000 - btc.exchange.cash
    assert set(btc.sides) == {"buy"} and D(985) < paid <= D(1000)
    assert D(985) < btc.value(PAIR) < D(1000)


def test_it_does_not_trade_while_the_answer_stays_the_same(btc):
    btc.step(20)
    count = len(btc.exchange.sent)
    for day in range(1, 10):
        btc.exchange.price[PAIR] = D(50_000 + 300 * (-1) ** day * day)
        btc.until(START + day * DAY + timedelta(hours=4))
    assert len(btc.exchange.sent) == count
    assert btc.rows("SELECT count(*) FROM week") == [(10,)]


def test_a_wide_spread_does_not_make_it_trade_a_little_every_day(btc, monkeypatch):
    btc.step(20)
    count, view = len(btc.exchange.sent), btc.exchange.view

    def wide(pairs):
        seen = view(pairs)
        coin = seen.coins[PAIR]
        coins = {PAIR: replace(coin, ask=coin.bid * D("1.009"))}
        return replace(seen, coins=coins)

    # The goal is worked out at the middle price, so it is now under what is held.
    monkeypatch.setattr(btc.exchange, "view", wide)
    btc.until(START + 3 * DAY + timedelta(hours=1))
    assert len(btc.exchange.sent) == count


def test_it_sells_all_on_any_day_and_buys_back(btc):
    btc.step(20)
    btc.shares = {"BTCUSDT": 0.0}
    btc.until(START + 2 * DAY + timedelta(hours=4))
    assert btc.sides[-1] == "sell" and btc.sold(PAIR)
    btc.shares = {"BTCUSDT": 1.0}
    btc.until(START + 4 * DAY)
    assert btc.sides[-1] == "buy" and btc.value(PAIR) > 950


def test_a_purchase_that_did_not_fill_is_tried_the_next_day(btc):
    btc.exchange.share = D("0.1")
    btc.until(START + timedelta(hours=1))
    assert btc.value(PAIR) < 500
    btc.exchange.share = None
    btc.until(START + DAY + timedelta(hours=1))
    assert btc.value(PAIR) > 950


def test_without_prices_it_neither_buys_nor_sells_and_says_so_once(btc):
    btc.step(20)
    count = len(btc.exchange.sent)
    btc.ready = False
    btc.until(START + 2 * DAY + timedelta(minutes=30))
    assert btc.messages == [MISSED_DAY] and len(btc.exchange.sent) == count
    btc.ready = True
    btc.until(START + 3 * DAY + timedelta(hours=1))
    assert btc.messages == [MISSED_DAY]


def test_cash_means_no_order(btc):
    btc.shares = {"BTCUSDT": 0.0}
    btc.until(START + 3 * DAY)
    assert not btc.exchange.sent and D(btc.ledger.state().total) == 1000


def test_a_loss_of_150_dollars_sells_everything_and_ends_it(btc):
    btc.step(20)
    btc.exchange.price[PAIR] = D(43_300)
    btc.step(3)
    assert not btc.sold(PAIR)
    btc.exchange.price[PAIR] = D(42_000)
    btc.step(20)
    assert "loss" in btc.holds and btc.sold(PAIR)
    count = len(btc.exchange.sent)
    btc.until(START + 3 * DAY)
    assert len(btc.exchange.sent) == count


def half_bought(btc):
    """Half a purchase fills. The next one is lost on its way there."""
    btc.exchange.share = D("0.5")
    btc.step()
    btc.exchange.share, btc.exchange.lose = None, "before"
    btc.until(START + timedelta(hours=1))
    btc.exchange.lose = None
    assert btc.sides == ["buy", "buy"] and len(btc.ledger.lost()) == 1
    assert 490 < btc.value(PAIR) < 500 and not btc.holds


@pytest.mark.parametrize("again", [False, True])
def test_a_lost_purchase_never_stops_a_sale(btc, again):
    half_bought(btc)
    btc.shares = {"BTCUSDT": 0.0}
    if again:
        btc.restart()
    btc.until(START + DAY + timedelta(hours=1))
    assert btc.sides == ["buy", "buy", "sell"] and btc.sold(PAIR)
    # It may still arrive, so its money stays aside and it is not bought again.
    btc.shares = {"BTCUSDT": 1.0}
    btc.until(START + 2 * DAY + timedelta(hours=1))
    assert btc.sides == ["buy", "buy", "sell"]


def test_a_lost_purchase_that_arrives_after_the_sale_is_sold_too(btc):
    half_bought(btc)
    btc.shares = {"BTCUSDT": 0.0}
    btc.until(START + DAY + timedelta(hours=1))
    btc.exchange.arrive(btc.exchange.sent[1])
    assert not btc.sold(PAIR)
    btc.until(START + DAY + timedelta(hours=2))
    assert btc.sides == ["buy", "buy", "sell", "sell"] and btc.sold(PAIR)
    assert not btc.ledger.lost() and not btc.holds


def test_the_owner_can_sell_everything(btc):
    btc.step(20)
    ask(btc.ledger, OWNER, "exit", btc.now)
    btc.step(20)
    assert btc.sold(PAIR)


def test_on_battery_it_waits(btc):
    btc.power = False
    btc.step(20)
    assert not btc.exchange.sent
    btc.power = True
    btc.step(20)
    assert "host" not in btc.holds or not btc.exchange.sent


def test_the_weekly_rule_cannot_use_the_larger_share(tmp_path):
    world = World(tmp_path)
    world.shares["AAAUSDT"] = 0.2
    with pytest.raises(ValueError, match="share"):
        world.step()
    assert not world.exchange.sent


@pytest.mark.parametrize(
    "change",
    [
        {"coins": ("ETHUSDT",)},
        {"coins": ("BTCUSDT", "ETHUSDT")},
        {"capital": 1001},
        {"loss_pct": 16},
        {"rule": "coins-weekly", "capital": 500},
        {"rule": "coins-weekly", "coins": ("ETHUSDT",)},
        {"rule": "other"},
        {"year": 2028},
    ],
)
def test_other_campaigns_are_refused(change):
    with pytest.raises(ValidationError):
        campaign(**change)


def test_it_may_run_into_the_next_year():
    plan = campaign(year=2026, start=date(2026, 12, 31))
    assert plan.last == date(2027, 2, 10)


def rising(days=CLOSES):
    return [100.0 + n for n in range(days)]


def test_it_needs_the_trend_on_sunday_and_the_average_today():
    up = rising()
    assert all(bitcoin_share(up, n) == 1 for n in range(7))
    assert bitcoin_share([*up[:-1], 100.0], 1) == 0  # Under its average today.
    assert bitcoin_share([*up[:-1], 100.0], 0) == 0
    # A close exactly on the average is not above it.
    level = [100.0] * (CLOSES - 29) + [90.0, 110.0] + [100.0] * 27
    assert bitcoin_share(level, 0) == 0
    assert bitcoin_share([*level[:-1], 100.1], 0) == 1
    # Prices from before the 50 days do not count.
    assert bitcoin_share([900.0] * 41 + up[41:], 0) == 1
    # The trend is Sunday's. A later rise does not count until the next Sunday.
    flat = [100.0] * (CLOSES - 1) + [150.0]
    assert bitcoin_share(flat, 1) == 0 and bitcoin_share(flat, 0) == 1


def test_an_unchanged_price_is_not_a_rise():
    assert bitcoin_share([100.0] * CLOSES, 0) == 0


@pytest.mark.parametrize("bad", [None, 0.0, -1.0, float("nan")])
def test_a_missing_or_impossible_close_is_refused(bad):
    with pytest.raises(ValueError):
        bitcoin_share([*rising(CLOSES - 1), bad], 0)
    with pytest.raises(ValueError):
        bitcoin_share([bad, *rising(CLOSES - 1)], 0)


@pytest.mark.parametrize("since", [-1, 7])
def test_there_are_at_most_six_days_since_sunday(since):
    with pytest.raises(ValueError):
        bitcoin_share(rising(), since)
