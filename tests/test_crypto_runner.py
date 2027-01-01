"""An invented exchange that loses replies, fills in part, charges late and lies."""

import random
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D

import pytest

from signal_foundry.boundary import FoundryError
from signal_foundry.trading import crypto_runner as runner_module
from signal_foundry.trading.control.host import Reading
from signal_foundry.trading.control.state import Party
from signal_foundry.trading.crypto_book import (
    Coin,
    Fill,
    Unavailable,
    Uncertain,
    View,
)
from signal_foundry.trading.crypto_feed import NotReady
from signal_foundry.trading.crypto_runner import (
    Campaign,
    Changed,
    Ledger,
    Runner,
    ask,
)

START = datetime(2027, 1, 11, 0, 0, tzinfo=UTC)  # a Monday
COINS = ("AAAUSDT", "BBBUSDT", "CCCUSDT")
OWNER = Party(role="owner", name="owner")
ACCOUNT = "a" * 64


class Exchange:
    """Prices are invented. ``odds`` is the chance of each kind of trouble."""

    def __init__(self, clock, odds=0.0, seed=0):
        self.clock, self.odds, self.random = clock, odds, random.Random(seed)
        self.cash = D(100_000)
        self.held = dict.fromkeys(("AAA/USD", "BBB/USD", "CCC/USD"), D(0))
        self.price = {"AAA/USD": D(100), "BBB/USD": D(4), "CCC/USD": D("0.02")}
        self.orders, self.fees, self.foreign, self.account = {}, [], (), ACCOUNT
        self.down = self.dark = False
        self.sent = []
        self.share = None  # Fraction filled. None fills everything.
        self.lose = None  # "before" or "after" the order arrives.
        self.power = None  # What it lets a purchase spend, if not all the cash.

    def trouble(self):
        return self.random.random() < self.odds

    def view(self, pairs):
        if self.down or self.trouble():
            raise Unavailable
        coins = {}
        for pair in pairs:
            bid = None if self.dark else self.price[pair]
            coins[pair] = Coin(
                pair,
                self.held[pair],
                self.held[pair],
                bid,
                None if bid is None else bid * D("1.001"),
                self.clock(),
                True,
                D(1) / self.price[pair],
                D("0.000001"),
                D("0.000001"),
            )
        working = tuple(c for c, o in self.orders.items() if not o.done)
        return View(
            self.account,
            self.clock(),
            self.cash,
            False,
            coins,
            working,
            self.foreign,
            self.power if self.power is not None else self.cash,
        )

    def find(self, client):
        if self.down or self.trouble():
            raise Unavailable
        return self.orders.get(client)

    def submit(self, order, claim):
        if self.down or self.trouble():
            raise Unavailable
        claim()
        self.sent.append(order)
        lost = self.lose or (
            self.random.choice(["before", "after"]) if self.trouble() else None
        )
        if lost == "before":
            raise Uncertain
        self.arrive(order)
        if lost:
            raise Uncertain

    def down_once(self):
        raise Unavailable

    def arrive(self, order):
        assert order.client not in self.orders, "sent twice"
        ask = self.price[order.pair] * D("1.001")
        price = ask if order.side == "buy" else self.price[order.pair]
        share = self.share if self.share is not None else D(1)
        if self.trouble():
            share = D(self.random.choice(["0", "0.25", "0.5"]))
        done = (order.quantity * share).quantize(D("0.000001"))
        if order.side == "buy":
            assert done * price <= self.cash
            self.cash -= done * price
            self.held[order.pair] += done
            self.fees.append((order.pair, done * D("0.0025")))
        else:
            assert done <= self.held[order.pair], "sold more than held"
            self.held[order.pair] -= done
            self.cash += done * price
            self.fees.append(("cash", done * price * D("0.0025")))
        self.orders[order.client] = Fill(
            order, True, done, price if done else D(0), f"id-{len(self.orders)}"
        )
        if not self.random.random() < self.odds * 3:
            self.charge()

    def charge(self):
        for name, amount in self.fees:
            if name == "cash":
                self.cash -= amount
            else:
                self.held[name] -= min(amount, self.held[name])
        self.fees.clear()

    def cancel(self, broker_id):
        for client, fill in self.orders.items():
            if fill.broker_id == broker_id:
                self.orders[client] = replace(fill, done=True)


class World:
    def __init__(self, folder, odds=0.0, seed=0, days=42):
        self.now, self.folder = START, folder
        self.exchange = Exchange(lambda: self.now, odds, seed)
        self.shares = {"AAAUSDT": 0.1, "BBBUSDT": 0.05, "CCCUSDT": 0.0}
        self.ready, self.messages, self.mute = True, [], False
        self.warmed = []
        self.power = self.asked = True
        campaign = Campaign(
            account=ACCOUNT,
            code="c" * 64,
            approved="invented",
            year=2027,
            coins=COINS,
            start=START.date(),
            days=days,
            capital=500,
            loss_pct=15,
        )
        view = Exchange(lambda: self.now).view(campaign.pairs)
        self.ledger = Ledger.create(folder / "ledger.sqlite", campaign, view, self.now)
        self.restart()

    def restart(self):
        self.ledger = Ledger(self.folder / "ledger.sqlite")
        self.runner = Runner(
            self.ledger, self.exchange, self, self, self, lambda: self.now
        )

    def decide(self, pairs, monday, *, patient):
        if not self.ready:
            raise NotReady
        return dict(self.shares), "e" * 64

    def warm(self, pairs, monday):
        self.warmed.append((self.now, monday))
        return len(self.warmed) > 1

    def reading(self, now, clock_error):
        return Reading(now, self.power, True, clock_error is not None, clock_error)

    def send(self, text):
        if self.mute:
            raise OSError
        self.messages.append(text)

    def step(self, count=1):
        for _ in range(count):
            self.now += timedelta(seconds=self.runner.step())

    @property
    def holds(self):
        return self.ledger.state().holds.reasons

    def value(self, pair):
        return self.exchange.held[pair] * self.exchange.price[pair]

    def sold(self, pair):
        """What is left is below the smallest order, worth one dollar here."""
        return self.value(pair) < 1

    def rows(self, query):
        with closing(sqlite3.connect(self.folder / "ledger.sqlite")) as db:
            return db.execute(query).fetchall()


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(runner_module, "_SYNC", 0)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def test_it_buys_the_decided_shares_once_and_then_leaves_them_alone(world):
    world.step(30)
    assert world.value("AAA/USD") == pytest.approx(D(50), rel=D("0.01"))
    assert world.value("BBB/USD") == pytest.approx(D(25), rel=D("0.01"))
    assert world.value("CCC/USD") == 0
    assert world.holds == set() and world.messages == []
    sent = len(world.exchange.sent)
    world.exchange.price["AAA/USD"] = D(120)
    world.step(200)
    assert len(world.exchange.sent) == sent
    assert D(world.ledger.state().total) > 505


def test_a_new_monday_sells_before_it_buys(world):
    world.step(30)
    world.shares = {"AAAUSDT": 0.0, "BBBUSDT": 0.02, "CCCUSDT": 0.1}
    before = len(world.exchange.sent)
    world.now = START + timedelta(days=7)
    world.step(30)
    sides = [(o.side, o.pair) for o in world.exchange.sent[before:]]
    assert sides == [("sell", "AAA/USD"), ("sell", "BBB/USD"), ("buy", "CCC/USD")]
    assert world.sold("AAA/USD")


def test_a_late_decision_waits_and_a_missed_monday_changes_nothing(world):
    world.ready = False
    world.step(5)
    assert world.exchange.sent == [] and world.holds == set()
    world.now = START + timedelta(days=1)
    world.ready = True
    world.step(5)
    assert world.exchange.sent == [] and world.ledger.week() is None


def test_purchases_stop_when_monday_ends_but_sales_go_on(world):
    world.step(30)
    world.shares = {"AAAUSDT": 0.0, "BBBUSDT": 0.05, "CCCUSDT": 0.1}
    world.now = START + timedelta(days=7, hours=23, minutes=59, seconds=30)
    world.exchange.share = D("0.5")
    world.step(3)
    world.now = START + timedelta(days=8, minutes=5)
    world.exchange.share = None
    world.step(30)
    assert world.sold("AAA/USD")
    assert "CCC/USD" not in {o.pair for o in world.exchange.sent}


@pytest.mark.parametrize("lost", ["before", "after"])
def test_a_lost_reply_never_doubles_an_order(world, lost):
    world.exchange.lose = lost
    world.step(1)
    while not world.exchange.sent:
        world.step()
    world.exchange.lose = None
    world.step(60)
    orders = world.rows("SELECT pair, result FROM orders ORDER BY number")
    assert orders[0] == ("AAA/USD", "absent" if lost == "before" else "done")
    # A purchase that vanished is not replaced this week. Others go on.
    assert sum(pair == "AAA/USD" for pair, _ in orders) == 1
    assert (world.value("AAA/USD") == 0) == (lost == "before")
    assert world.value("BBB/USD") == pytest.approx(D(25), rel=D("0.01"))
    assert world.holds == set()


@pytest.mark.parametrize("leaving", [False, True])
def test_an_order_that_arrives_after_it_was_written_off_is_adopted(world, leaving):
    """Its money was set aside, so nothing is bought twice."""
    world.exchange.lose = "before"
    while not world.exchange.sent:
        world.step()
    world.exchange.lose = None
    late = world.exchange.sent[0]
    world.step(40)
    assert world.ledger.waiting() is None and len(world.ledger.lost()) == 1
    world.now = START + timedelta(days=7)
    world.step(20)
    assert [o.pair for o in world.exchange.sent].count(late.pair) == 1
    if leaving:
        ask(world.ledger, OWNER, "exit", world.now)
        world.step(20)
    find, calls = world.exchange.find, []
    world.exchange.find = lambda c: calls.append(c) or (
        find(c) if len(calls) > 1 else world.exchange.down_once()
    )
    world.exchange.arrive(late)
    world.step(20)
    assert world.holds == ({"exit"} if leaving else set())
    assert world.ledger.lost() == []
    assert world.sold(late.pair) if leaving else 49 < world.value(late.pair) <= 50


def test_a_vanished_sale_waits_for_the_next_week_unless_leaving(world):
    world.step(30)
    world.shares["AAAUSDT"] = 0.05
    world.now, world.exchange.lose = START + timedelta(days=7), "before"
    before = len(world.exchange.sent)
    world.step(40)
    assert len(world.exchange.sent) == before + 1
    world.exchange.lose = None
    world.now = START + timedelta(days=14)
    world.step(20)
    assert world.value("AAA/USD") == pytest.approx(D(25), rel=D("0.02"))


def test_a_vanished_sale_is_repeated_when_leaving(world):
    world.step(30)
    world.exchange.lose = "before"
    ask(world.ledger, OWNER, "exit", world.now)
    while len(world.exchange.sent) < 3:
        world.step()
    world.exchange.lose = None
    world.step(60)
    assert all(map(world.sold, world.exchange.held))


def test_no_order_without_buying_power_but_sales_continue(world):
    world.exchange.power = D(0)
    world.step(20)
    assert world.exchange.sent == []
    world.exchange.power = None
    world.step(20)
    world.exchange.power = D(0)
    ask(world.ledger, OWNER, "exit", world.now)
    world.step(20)
    assert all(map(world.sold, world.exchange.held))


def test_a_coin_no_longer_traded_keeps_its_share_in_cash(world):
    view = world.exchange.view

    def without(pairs):
        found = view(pairs)
        gone = replace(
            found.coins["AAA/USD"],
            bid=None,
            ask=None,
            quoted_at=None,
            tradable=False,
            minimum=D(0),
            increment=D(0),
            price_increment=D(0),
        )
        return replace(found, coins={**found.coins, "AAA/USD": gone})

    world.exchange.view = without
    world.step(20)
    assert world.value("AAA/USD") == 0
    assert world.value("BBB/USD") == pytest.approx(D(25), rel=D("0.01"))


def test_one_dark_coin_is_waited_for_until_noon(world):
    view = world.exchange.view

    def dark(pairs):
        found = view(pairs)
        coin = replace(found.coins["AAA/USD"], bid=None, ask=None, quoted_at=None)
        return replace(found, coins={**found.coins, "AAA/USD": coin})

    world.exchange.view = dark
    world.step(20)
    assert world.ledger.week() is None
    world.now = START + timedelta(hours=12)
    world.step(20)
    assert {o.pair for o in world.exchange.sent} == {"BBB/USD"}


def test_a_held_coin_without_a_price_stops_purchases(world):
    world.step(30)
    world.exchange.dark = True
    world.step(2)
    assert "data" in world.holds
    world.exchange.dark = False
    world.step(2)
    assert world.holds == set()


def test_a_replaced_ledger_stops_everything(world):
    other = world.ledger.campaign.model_copy(update={"approved": "another"})
    with closing(sqlite3.connect(world.folder / "ledger.sqlite")) as db, db:
        db.execute("UPDATE campaign SET value=?", (runner_module.encode(other.wire()),))
    with pytest.raises(FoundryError, match="crypto_ledger"):
        world.step()
    (world.folder / "ledger.sqlite").unlink()
    with pytest.raises(sqlite3.OperationalError):
        world.step()
    assert not (world.folder / "ledger.sqlite").exists()


def test_an_order_is_not_written_off_too_soon(world):
    """The provider can take a moment to show an order that did arrive."""
    find, slow = world.exchange.find, START + timedelta(seconds=90)
    world.exchange.find = lambda client: find(client) if world.now > slow else None
    arrive = world.exchange.arrive
    world.exchange.arrive = lambda order: None
    world.step(3)
    assert world.ledger.waiting() and len(world.exchange.sent) == 1
    world.exchange.arrive = arrive
    arrive(world.exchange.sent[0])
    world.step(40)
    assert world.holds == set()
    assert world.rows("SELECT result FROM orders ORDER BY number")[0] == ("done",)


@pytest.mark.parametrize("outage", [0, 170])
def test_a_slow_arrival_is_still_recorded(world, outage):
    """Neither a few quick looks nor one look after an outage writes it off."""
    world.exchange.lose = "before"
    while not world.exchange.sent:
        world.step()
    world.exchange.lose = None
    if outage:
        world.now += timedelta(seconds=outage)
        world.step()
    else:
        world.step(8)
    assert world.ledger.waiting()
    world.exchange.arrive(world.exchange.sent[0])
    world.step(40)
    assert "untrusted" not in world.holds
    assert world.rows("SELECT result FROM orders ORDER BY number")[0] == ("done",)


def test_money_that_may_still_owe_a_fee_is_not_spent(world):
    state = world.ledger.state()
    owed = state.cash.model_copy(update={"room": "499.5"})
    world.ledger.save(state.model_copy(update={"cash": owed}), world.now)
    world.step(10)
    assert world.exchange.sent == [] and world.ledger.week() is not None


def test_an_order_that_never_settles_freezes_and_can_still_be_recorded(world):
    find = world.exchange.find
    world.exchange.find = lambda client: replace(
        find(client), quantity=find(client).quantity / 2
    )
    world.step(80)
    assert "untrusted" in world.holds and len(world.exchange.sent) == 1
    assert "frozen" in world.messages[-1]
    world.exchange.find = find
    world.step(5)
    assert world.ledger.waiting() is None and "untrusted" in world.holds


def test_a_stuck_order_is_cancelled_and_its_part_kept(world):
    real = world.exchange.arrive

    def stuck(order):
        world.exchange.share = D("0.5")
        real(order)
        fill = world.exchange.orders[order.client]
        world.exchange.orders[order.client] = replace(fill, done=False)
        world.exchange.arrive, world.exchange.share = real, None

    world.exchange.arrive = stuck
    world.step(40)
    assert world.value("AAA/USD") == pytest.approx(D(50), rel=D("0.01"))
    assert world.holds == set() and world.exchange.sent[0].pair == "AAA/USD"


def test_the_loss_limit_needs_two_readings_and_sells_everything(world):
    world.step(30)
    state = world.ledger.state()
    world.ledger.save(state.model_copy(update={"high": "571"}), world.now)
    price = world.exchange.price["AAA/USD"]
    world.exchange.price["AAA/USD"] = D(80)
    world.step()
    world.exchange.price["AAA/USD"] = price
    world.step(3)
    assert "loss" not in world.holds
    world.exchange.price["AAA/USD"] = D(80)
    world.step(20)
    assert "loss" in world.holds and all(map(world.sold, world.exchange.held))
    sent = len(world.exchange.sent)
    world.now = START + timedelta(days=7, minutes=1)
    world.step(20)
    assert len(world.exchange.sent) == sent and "loss limit" in world.messages[-1]
    with pytest.raises(FoundryError):
        ask(world.ledger, OWNER, "clear", world.now)


def test_a_low_price_that_stands_for_a_minute_counts_without_a_new_quote(world):
    world.step(30)
    state = world.ledger.state()
    world.ledger.save(state.model_copy(update={"high": "571"}), world.now)
    world.exchange.price["AAA/USD"] = D(80)
    view, stamp = world.exchange.view, world.now

    def quiet(pairs):
        found = view(pairs)
        coins = {p: replace(c, quoted_at=stamp) for p, c in found.coins.items()}
        return replace(found, coins=coins)

    world.exchange.view = quiet
    world.step(3)
    assert "loss" not in world.holds
    world.step(6)
    assert "loss" in world.holds


def test_exit_sells_all_and_freeze_sends_nothing(world):
    world.step(30)
    ask(world.ledger, Party(role="agent", name="desk-a"), "freeze", world.now)
    ask(world.ledger, OWNER, "exit", world.now)
    sent = len(world.exchange.sent)
    world.step(30)
    assert len(world.exchange.sent) == sent and world.exchange.held["AAA/USD"]


def test_exit_works_on_any_day(world):
    world.step(30)
    world.now = START + timedelta(days=3)
    ask(world.ledger, OWNER, "exit", world.now)
    world.step(20)
    assert all(map(world.sold, world.exchange.held))


def test_a_late_exit_warns(world):
    world.step(30)
    ask(world.ledger, OWNER, "exit", world.now)
    world.exchange.share = D(0)
    world.step(150)
    assert any("deadline" in text for text in world.messages)
    assert 5 < len([o for o in world.exchange.sent if o.side == "sell"]) < 60


def test_a_pause_stops_purchases_and_resume_allows_them(world):
    ask(world.ledger, OWNER, "pause", world.now)
    world.step(10)
    assert world.exchange.sent == [] and world.ledger.week() is not None
    ask(world.ledger, OWNER, "resume", world.now)
    world.step(10)
    assert world.exchange.sent


@pytest.mark.parametrize("change", ["cash", "coin", "foreign", "account", "order"])
def test_anything_not_ours_freezes(world, change):
    world.step(30)
    if change == "cash":
        world.exchange.cash += D("0.01")
    elif change == "coin":
        world.exchange.held["CCC/USD"] += D("0.000001")
    elif change == "foreign":
        world.exchange.foreign = ("ZZZ/USD",)
    elif change == "account":
        world.exchange.account = "b" * 64
    else:
        fill = next(iter(world.exchange.orders.values()))
        world.exchange.orders["someone-else"] = replace(fill, done=False)
    world.step(80)
    assert "untrusted" in world.holds


def test_a_change_made_while_connecting_stops_the_order(world):
    submit = world.exchange.submit

    def slow(order, claim):
        ask(world.ledger, OWNER, "pause", world.now)
        return submit(order, claim)

    world.exchange.submit = slow
    world.step(5)
    assert world.exchange.sent == [] and "pause" in world.holds


def test_a_slow_connection_stops_the_order(world):
    submit = world.exchange.submit

    def slow(order, claim):
        world.now += timedelta(seconds=16)
        return submit(order, claim)

    world.exchange.submit = slow
    world.step(5)
    assert world.exchange.sent == [] and world.ledger.waiting() is None


def test_outage_sleep_and_battery_block_purchases_then_clear(world):
    world.power = False
    world.step(3)
    assert "host" in world.holds and world.exchange.sent == []
    assert any("battery" in text for text in world.messages)
    world.power, world.exchange.down = True, True
    world.step(3)
    assert {"data", "host"} <= world.holds
    world.exchange.down = False
    world.now += timedelta(hours=1)
    world.step(1)
    assert "slept" in world.messages[-1]
    world.step(10)
    assert world.holds == set() and world.exchange.sent


def test_no_quotes_means_no_orders(world):
    world.exchange.dark = True
    world.step(10)
    assert world.exchange.sent == []
    world.exchange.dark = False
    world.step(30)
    world.exchange.dark = True
    ask(world.ledger, OWNER, "exit", world.now)
    sent = len(world.exchange.sent)
    world.step(5)
    assert len(world.exchange.sent) == sent


def test_messages_that_fail_block_purchases_until_one_works(world):
    world.mute, world.power = True, False
    world.step(2)
    assert "alerts" in world.holds
    world.power = True
    world.step(3)
    assert world.exchange.sent == [] and "alerts" in world.holds
    world.mute = False
    world.step(10)
    assert world.holds == set() and world.exchange.sent


def test_after_the_last_day_it_holds_and_buys_nothing(tmp_path):
    world = World(tmp_path, days=3)
    world.step(30)
    held, sent = dict(world.exchange.held), len(world.exchange.sent)
    world.now = START + timedelta(days=7, minutes=1)
    world.step(20)
    assert world.exchange.held == held and len(world.exchange.sent) == sent


@pytest.mark.parametrize("seed", range(40))
def test_weeks_of_trouble_and_kills_never_lose_track(tmp_path, seed, monkeypatch):
    """Kill it at random writes. Whatever happens, the money still adds up."""
    world, chance = World(tmp_path, odds=0.08, seed=seed), random.Random(seed)

    class Killed(BaseException):
        pass

    for name in ("_save", "settle", "claim", "decide"):
        real = getattr(Ledger, name)

        def wrapped(self, *args, _real=real, **kwargs):
            if chance.random() < 0.01:
                raise Killed
            result = _real(self, *args, **kwargs)
            if chance.random() < 0.01:
                raise Killed
            return result

        monkeypatch.setattr(Ledger, name, wrapped)
    for week in range(4):
        world.now = START + timedelta(days=7 * week)
        world.shares = {c: chance.choice([0.0, 0.03, 0.1]) for c in COINS}
        for _ in range(150):
            try:
                world.step()
            except Killed:
                world.now += timedelta(seconds=5)
                world.restart()
        for pair in world.exchange.price:
            world.exchange.price[pair] *= D(chance.choice(["0.97", "1", "1.03"]))
            world.exchange.price[pair] = world.exchange.price[pair].quantize(
                D("0.0001")
            )
    state, exchange = world.ledger.state(), world.exchange
    names = [o.client for o in exchange.sent]
    assert len(names) == len(set(names))
    known = {c for (c,) in world.rows("SELECT client FROM orders")}
    assert set(exchange.orders) <= set(names) <= known
    assert "untrusted" not in state.holds.reasons
    if world.ledger.waiting() is None:
        for pair, amount in state.coins.items():
            gap = D(amount.quantity) - exchange.held[pair]
            assert 0 <= gap <= D(amount.room)


def test_files_are_fetched_on_sunday(world):
    world.now = START + timedelta(days=5)
    world.step(3)
    assert world.warmed == []
    world.now = START + timedelta(days=6)
    world.step(6)
    assert [m for _, m in world.warmed] == [date(2027, 1, 18)] * 2


def test_a_decision_that_ends_on_tuesday_is_not_saved(world):
    decide = world.runner.prices.decide

    def slow(*args, **kwargs):
        world.now = START + timedelta(days=1, seconds=5)
        return decide(*args, **kwargs)

    world.decide = slow
    world.now = START + timedelta(hours=23, minutes=59, seconds=56)
    world.step(3)
    assert world.ledger.week() is None


@pytest.mark.parametrize("change", ["id", "shrinks", "vanishes"])
def test_reports_that_contradict_earlier_ones_freeze(world, change):
    while not world.exchange.sent:
        world.step()
    find = world.exchange.find
    whole = find(world.exchange.sent[0].client)
    part = replace(whole, done=False, quantity=whole.quantity / 2)
    world.exchange.find = lambda client: part
    world.step()
    later = {
        "id": replace(part, broker_id="another"),
        "shrinks": replace(part, done=True, quantity=D(0), price=D(0)),
        "vanishes": None,
    }[change]
    world.exchange.find = lambda client: later
    world.step()
    assert world.ledger.waiting()
    world.step(70)
    assert "untrusted" in world.holds and world.ledger.waiting()


def test_a_wrong_answer_about_an_old_order_freezes_at_once(world):
    """It was written off. A report about some other order must not pass for it."""
    world.exchange.lose = "before"
    while not world.exchange.sent:
        world.step()
    world.exchange.lose = None
    late = world.exchange.sent[0]
    world.step(40)
    assert len(world.ledger.lost()) == 1 and "untrusted" not in world.holds
    world.exchange.arrive(late)
    real = world.exchange.find(late.client)
    wrong = replace(real, order=replace(late, client="another"))
    world.exchange.find = lambda client: wrong
    world.step()
    assert "untrusted" in world.holds and len(world.ledger.lost()) == 1


def test_the_last_check_before_sending(world):
    """It covers the exact order, its deadline and every hold."""
    state, end = world.ledger.state(), world.now + timedelta(seconds=9)
    world.ledger.save(
        state.model_copy(
            update={"holds": state.holds.model_copy(update={"active": ()})}
        ),
        world.now,
    )
    order = runner_module.Order("one", "AAA/USD", "buy", D(1), D(1))
    now = lambda: world.now  # noqa: E731
    assert not world.ledger.sendable(order, now)
    monday = date(2027, 1, 11)
    world.ledger.claim(world.ledger.state(), order, monday, False, world.now, end)
    assert world.ledger.sendable(order, now)
    assert not world.ledger.sendable(order, lambda: end)
    assert not world.ledger.sendable(replace(order, quantity=D(2)), now)


def test_a_missed_week_is_told_once_even_if_the_first_try_fails(world):
    world.ready = False
    world.now = START + timedelta(hours=23, minutes=58)
    world.step()
    assert not world.messages
    world.mute, world.now = True, START + timedelta(days=1)
    world.step(2)
    assert "alerts" in world.holds
    world.mute = False
    world.step(3)
    world.restart()
    world.step(3)
    assert world.messages.count(runner_module.MISSED) == 1
    assert "alerts" not in world.holds


def test_no_download_while_an_exit_waits_for_a_price(world):
    world.step(9)
    world.now = START + timedelta(days=6)
    ask(world.ledger, OWNER, "exit", world.now)
    world.exchange.dark = True
    world.step(5)
    assert world.warmed == [] and world.value("AAA/USD") > 1


def test_no_new_decision_without_a_price_for_what_is_held(world):
    world.step(9)
    world.now = START + timedelta(days=7, hours=13)
    view = world.exchange.view

    def one_dark(pairs):
        found = view(pairs)
        coin = replace(found.coins["AAA/USD"], bid=None, ask=None, quoted_at=None)
        return replace(found, coins={**found.coins, "AAA/USD": coin})

    world.exchange.view = one_dark
    world.step(5)
    assert world.ledger.week().monday == START.date()
    world.exchange.view = view
    world.step(5)
    assert world.ledger.week().monday == START.date() + timedelta(days=7)


def test_late_fees_of_the_last_campaign_carry_over(world, tmp_path):
    held = runner_module.Held
    left = runner_module.Book(
        held(D(100000), D("0.3")),
        {"AAA/USD": held(D(0), D("0.02")), "BBB/USD": held()},
    )
    view = world.exchange.view(world.ledger.campaign.pairs)
    ledger = runner_module.Ledger.create(
        tmp_path / "next.sqlite", world.ledger.campaign, view, START, left
    )
    assert ledger.state().cash.room == "0.3"
    assert ledger.state().coins["AAA/USD"].room == "0.02"


def test_many_missing_orders_are_asked_about_in_turn_also_after_a_restart(world):
    order = runner_module.Order("", "AAA/USD", "buy", D("0.01"), D(1))
    names = [f"fc-{n:06d}" for n in range(12)]
    for name in names:
        ledger = world.ledger
        gone = replace(order, client=name)
        ledger.claim(ledger.state(), gone, START.date(), False, world.now, world.now)
        ledger.settle(ledger.state(), [(ledger.waiting(), None)], world.now)
    asked, find = [], world.exchange.find
    world.exchange.find = lambda client: asked.append(client) or find(client)
    for _ in range(3):
        before = len(asked)
        world.runner.step()
        world.now += timedelta(seconds=60)
        assert len([n for n in asked[before:] if n in names]) == 5
        world.restart()
    assert set(names) <= set(asked)


def test_an_open_order_blocks_others_and_an_unknown_one_freezes(world):
    world.shares["BBBUSDT"] = 0.0
    world.exchange.lose = "before"
    world.step(20)
    (lost,) = world.exchange.sent
    assert world.ledger.lost()
    world.exchange.lose = None
    world.shares["BBBUSDT"] = 0.1
    opened = runner_module.Fill(lost, False, D(0), D(0), "id-0")
    world.exchange.orders[lost.client] = opened
    world.now = START + timedelta(days=7)
    world.step(5)
    assert world.exchange.sent == [lost] and "untrusted" not in world.holds
    stranger = replace(lost, client="someone-else")
    world.exchange.orders["someone-else"] = replace(opened, order=stranger)
    world.step()
    assert "untrusted" in world.holds


def test_a_low_on_other_coins_does_not_confirm_a_low(world):
    world.step(9)
    runner, state = world.runner, world.ledger.state()
    view = world.exchange.view(world.ledger.campaign.pairs)
    fallen = state.model_copy(update={"high": "1000"})
    first = runner._value(fallen, view, world.now)
    assert first.low and "loss" not in first.holds.reasons
    later = world.now + timedelta(minutes=2)
    assert "loss" in runner._value(first, view, later).holds.reasons
    changed = runner._value(first.model_copy(update={"quoted": {}}), view, later)
    assert changed.low and "loss" not in changed.holds.reasons


def test_an_exit_right_after_a_purchase_still_warns(world):
    world.shares["BBBUSDT"] = 0.0
    while world.value("AAA/USD") == 0 or world.ledger.waiting():
        world.step()
    ask(world.ledger, OWNER, "exit", world.now)
    world.exchange.down = True
    world.step(70)
    assert any("deadline" in message for message in world.messages)


def test_two_writers_cannot_overwrite_each_other(world):
    old = world.ledger.state()
    world.ledger.save(old, world.now)
    with pytest.raises(Changed):
        world.ledger.save(old, world.now)


def test_only_one_order_can_be_open(world):
    state = world.ledger.state()
    order = runner_module.Order("one", "AAA/USD", "buy", D(1), D(1))
    monday, end = date(2027, 1, 11), world.now
    world.ledger.claim(state, order, monday, False, world.now, end)
    state = world.ledger.state()
    with pytest.raises(sqlite3.IntegrityError):
        world.ledger.claim(
            state, replace(order, client="two"), monday, False, world.now, end
        )
    assert world.ledger.state().version == state.version


def test_a_ledger_starts_only_from_an_empty_account(tmp_path):
    world = World(tmp_path)
    campaign, view = world.ledger.campaign, world.exchange.view(
        world.ledger.campaign.pairs
    )
    held = {**view.coins, "AAA/USD": replace(view.coins["AAA/USD"], quantity=D(1))}
    for bad in (
        replace(view, account="b" * 64),
        replace(view, blocked=True),
        replace(view, working=("x",)),
        replace(view, foreign=("x",)),
        replace(view, coins=held),
        replace(view, cash=D(499)),
    ):
        with pytest.raises(FoundryError):
            Ledger.create(tmp_path / "other.sqlite", campaign, bad, START)
    assert not (tmp_path / "other.sqlite").exists()


@pytest.mark.parametrize(
    "bad",
    [
        {"coins": ("BBBUSDT", "AAAUSDT")},
        {"coins": ("AAAUSDT", "BTCUSDT")},
        {"coins": tuple(f"C{n:02}USDT" for n in range(11))},
        {"start": date(2026, 12, 30)},
        {"loss_pct": 16},
        {"capital": 501},
        {"environment": "alpaca-live"},
    ],
)
def test_a_campaign_cannot_exceed_what_was_agreed(world, bad):
    with pytest.raises(ValueError):
        Campaign.model_validate({**world.ledger.campaign.model_dump(), **bad})
