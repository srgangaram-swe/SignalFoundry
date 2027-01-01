"""Invented balances. Each case is one way the books could stop adding up."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D

import pytest

from signal_foundry.trading.crypto_book import (
    Book,
    Coin,
    Fill,
    Held,
    Order,
    View,
    equity,
    goals,
    pick,
    quote,
    settle,
)

NOW = datetime(2027, 1, 11, 4, tzinfo=UTC)
A = Coin(
    "AAA/USD", D(0), D(0), D(10), D("10.02"), NOW, True, D("0.1"), D("0.01"), D("0.01")
)
B = replace(A, pair="BBB/USD", quantity=D(3), available=D(3))
VIEW = View("a" * 64, NOW, D(1000), False, {"AAA/USD": A, "BBB/USD": B}, (), ())
BOOK = Book(Held(D(1000)), {"AAA/USD": Held(), "BBB/USD": Held(D(3))})
BUY = Order("one", "AAA/USD", "buy", D(2), D("10.05"))
SELL = Order("two", "BBB/USD", "sell", D(2), D("9.90"))


def after(cash, a="0", b="3"):
    coins = {
        "AAA/USD": replace(A, quantity=D(a), available=D(a)),
        "BBB/USD": replace(B, quantity=D(b), available=D(b)),
    }
    return replace(VIEW, cash=D(cash), coins=coins)


def fill(order, quantity, price):
    return Fill(order, True, D(quantity), D(price), "id")


def test_a_purchase_and_its_late_fee_settle_once():
    book = settle(BOOK, after("979.98", "2"), (BUY, fill(BUY, "2", "10.01")))
    assert book and book.coins["AAA/USD"] == Held(D(2), D("0.006"))
    charged = settle(book, after("979.98", "1.995"))
    assert charged and charged.coins["AAA/USD"] == Held(D("1.995"), D("0.001"))
    assert settle(charged, after("979.98", "1.99")) is None


def test_a_sale_pays_its_fee_in_cash():
    book = settle(BOOK, after("1019.95", b="1"), (SELL, fill(SELL, "2", "10")))
    assert book and book.cash.quantity == D("1019.95")
    assert D("0.009") < book.cash.room < D("0.03")


def test_two_orders_that_finish_together_settle_together():
    both = ((BUY, fill(BUY, "2", "10.01")), (SELL, fill(SELL, "2", "10")))
    book = settle(BOOK, after("999.93", "2", "1"), *both)
    assert book and book.coins["BBB/USD"].quantity == D(1)
    assert settle(BOOK, after("999.93", "2", "1"), both[0]) is None


def test_a_small_drift_is_refused_every_time():
    for cash in ("999.99", "1000.01"):
        assert settle(BOOK, after(cash)) is None
    for held in ("0.00000001", "0.1"):
        assert settle(BOOK, after("1000", held)) is None


def test_selling_everything_ends_the_allowance():
    book = Book(Held(D(1000)), {**BOOK.coins, "BBB/USD": Held(D(2), D("0.006"))})
    sold = settle(book, after("1020", b="0"), (SELL, fill(SELL, "2", "10")))
    assert sold and sold.coins["BBB/USD"] == Held(D(0), D(0))


@pytest.mark.parametrize(
    ("view", "order", "report"),
    [
        (after("979.8", "2"), BUY, fill(BUY, "2", "10.10")),  # past its limit
        (after("980.4", b="1"), SELL, fill(SELL, "2", "9.80")),
        (after("969.97", "3"), BUY, fill(BUY, "3", "10.01")),  # more than asked
        (after("979.98", "2"), BUY, fill(replace(BUY, client="x"), "2", "10.01")),
        (after("1000", "2"), BUY, fill(BUY, "2", "10.01")),  # cash not moved yet
        (after("979.98"), BUY, fill(BUY, "2", "10.01")),  # coins not here yet
        (after("979.98", "2"), BUY, None),
        (replace(VIEW, coins={"AAA/USD": A}), None, None),
    ],
)
def test_a_report_the_account_does_not_prove_is_refused(view, order, report):
    reports = [(order, report)] if report else []
    assert settle(BOOK, view, *reports) is None


@pytest.mark.parametrize(
    ("change", "usable"),
    [
        ({}, True),
        ({"quoted_at": NOW - timedelta(seconds=180)}, True),
        ({"quoted_at": NOW - timedelta(seconds=181)}, False),
        ({"quoted_at": NOW + timedelta(seconds=2)}, True),
        ({"quoted_at": NOW + timedelta(seconds=3)}, False),
        ({"bid": D(11)}, False),
        ({"bid": D(0)}, False),
        ({"bid": None}, False),
        ({"ask": None}, False),
        ({"quoted_at": None}, False),
    ],
)
def test_only_a_recent_two_sided_quote_counts(change, usable):
    coin = replace(B, **change)
    assert (quote(coin, NOW) is not None) == usable
    view = replace(VIEW, coins={"BBB/USD": coin})
    assert (equity(D(5), view) == D(35)) == usable
    # A coin that is not held cannot spoil the total.
    empty = replace(coin, quantity=D(0))
    assert equity(D(5), replace(VIEW, coins={"BBB/USD": empty})) == D(5)


def test_goals_are_coins_rounded_down():
    found = goals({"AAA/USD": 0.1, "BBB/USD": 0.0}, D(500), VIEW)
    assert found == {"AAA/USD": D("4.99"), "BBB/USD": D(0)}
    dark = replace(VIEW, coins={**VIEW.coins, "AAA/USD": replace(A, bid=None)})
    assert goals({"AAA/USD": 0.1, "BBB/USD": 0.0}, D(500), dark) is None
    assert goals({"AAA/USD": 0.0, "BBB/USD": 0.0}, D(500), dark) is not None
    kept = {**dark.coins, "AAA/USD": replace(dark.coins["AAA/USD"], quantity=D(1))}
    left = goals(
        {"AAA/USD": 0.1, "BBB/USD": 0.0},
        D(500),
        replace(dark, coins=kept),
        patient=False,
    )
    assert left == {"AAA/USD": D(1), "BBB/USD": D(0)}


@pytest.mark.parametrize(
    "shares",
    [
        {"AAA/USD": 0.1},
        {"AAA/USD": 0.11, "BBB/USD": 0.0},
        {"AAA/USD": -0.1, "BBB/USD": 0.0},
        {"AAA/USD": float("nan"), "BBB/USD": 0.0},
    ],
)
def test_goals_refuse_bad_shares(shares):
    with pytest.raises(ValueError):
        goals(shares, D(500), VIEW)


def choose(a, b, view=VIEW, **change):
    rules = {
        "total": D(500),
        "cash": D(500),
        "buy": True,
        "sell": True,
        "leaving": False,
        **change,
    }
    most = rules.pop("most", D(500))
    most = {"AAA/USD": most, "BBB/USD": most}
    return pick(
        {"AAA/USD": D(a), "BBB/USD": D(b)},
        view,
        most=most,
        spent=rules.pop("spent", {}),
        **rules,
    )


def with_(name, **change):
    coins = {**VIEW.coins, name: replace(VIEW.coins[name], **change)}
    return replace(VIEW, coins=coins)


def test_sales_come_first_and_hold_back_purchases():
    assert choose("2", "0") == ("BBB/USD", "sell", D(3), D("9.98"))
    assert choose("2", "0", leaving=True) == ("BBB/USD", "sell", D(3), D("9.90"))
    assert choose("2", "3") == ("AAA/USD", "buy", D(2), D("10.04"))
    for blocked in (
        with_("BBB/USD", bid=None),
        with_("BBB/USD", available=D(0)),
    ):
        assert choose("2", "0", blocked) is None
    # One that can no longer be sold does not hold back the others.
    stuck = with_("BBB/USD", tradable=False, minimum=D(0), increment=D(0))
    assert choose("2", "0", stuck) == ("AAA/USD", "buy", D(2), D("10.04"))
    assert choose("2", "0", sell=False) is None
    assert choose("2", "0", skip=frozenset({("sell", "BBB/USD")})) is None
    # A lost purchase of a coin never stops its sale.
    lost = frozenset({("buy", "BBB/USD")})
    assert choose("2", "0", skip=lost) == ("BBB/USD", "sell", D(3), D("9.98"))


def test_it_sells_only_what_is_available_and_buys_only_what_it_can_pay_for():
    part = with_("BBB/USD", available=D("1.5"))
    assert choose("0", "0", part) == ("BBB/USD", "sell", D("1.5"), D("9.98"))
    assert choose("2", "3", cash=D(15)) == ("AAA/USD", "buy", D("1.49"), D("10.04"))
    assert choose("2", "3", cash=D(-1)) is None


def test_a_purchase_stays_within_its_dollars_and_can_be_sold_again():
    assert choose("2", "3", most=D(15)) == ("AAA/USD", "buy", D("1.49"), D("10.04"))
    some = with_("AAA/USD", quantity=D("0.5"))
    assert choose("2", "3", some, most=D(15)) == (
        "AAA/USD",
        "buy",
        D("0.99"),
        D("10.04"),
    )
    assert choose("2", "3", some, most=D(4)) is None
    assert choose("2", "3", most=D(15), spent={"AAA/USD": D(10)}) == (
        "AAA/USD",
        "buy",
        D("0.49"),
        D("10.04"),
    )
    assert choose("0.1", "3") is None  # the fee would leave less than one lot
    assert choose("0.12", "3") is not None


def test_small_and_expensive_trades_are_left_alone():
    assert choose("0", "2.91") is None  # below the smallest order
    assert choose("0", "2.95") is None
    assert choose("0", "2.8", total=D(2000)) is None  # under 0.2% of the account
    assert choose("2", "3", with_("AAA/USD", ask=D("10.11"))) is None  # wide spread
    assert choose("2", "3", with_("AAA/USD", tradable=False)) is None
    assert choose("2", "3", with_("AAA/USD", ask=None)) is None
    assert choose("2", "3", buy=False) is None
    assert choose("2", "3", skip=frozenset({("buy", "AAA/USD")})) is None
    assert choose("2", "3", skip=frozenset({("sell", "AAA/USD")})) is not None


def test_a_coarse_price_step_never_moves_a_limit_the_wrong_way():
    coarse = with_("AAA/USD", ask=D("10.0"), bid=D("9.9"), price_increment=D("0.1"))
    choice = choose("2", "3", coarse)
    assert choice is None or choice[3] >= D("10.0")
