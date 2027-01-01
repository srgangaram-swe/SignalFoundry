"""The weekly put rule and its replay, checked with invented prices only."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from signal_foundry.trading.put_replay import (
    Offer,
    Replay,
    drawdown,
    growth,
    replay,
    sortino,
)
from signal_foundry.trading.put_rule import (
    Put,
    Sale,
    choose,
    delivery_fee,
    expiry_after,
    rising,
    sale_fee,
    sell,
    strike_for,
    value,
    years,
)

FRIDAY = date(2030, 1, 4)
EXPIRY = datetime(2030, 1, 11, 8, tzinfo=UTC)
SOLD = datetime(2030, 1, 5, 4, tzinfo=UTC)
prices = st.floats(1, 1e6)
vols = st.floats(0.05, 3)
terms = st.floats(1 / 365, 1)


def put(strike: float = 90, name: str = "P", expiry: datetime = EXPIRY) -> Put:
    return Put(name, strike, expiry)


def test_known_value() -> None:
    # Hull's example: 42, 40, half a year, 20%, here at a zero interest rate.
    d1 = (math.log(42 / 40) + 0.01) / (0.2 * math.sqrt(0.5))
    d2 = d1 - 0.2 * math.sqrt(0.5)

    def below(x: float) -> float:
        return math.erfc(x / math.sqrt(2)) / 2

    assert value(42, 40, 0.5, 0.2) == pytest.approx(40 * below(d2) - 42 * below(d1))
    assert value(100, 100, 1, 0.2) == pytest.approx(7.965567)


@given(prices, prices, terms, vols)
def test_value_bounds(spot: float, strike: float, left: float, vol: float) -> None:
    found = value(spot, strike, left, vol)
    slack = 1e-9 * (spot + strike)
    assert max(strike - spot, 0) - slack <= found <= strike + slack


@given(prices, terms, vols, st.floats(0.05, 0.45))
def test_strike_has_the_wanted_delta(
    spot: float, left: float, vol: float, delta: float
) -> None:
    strike = strike_for(spot, left, vol, delta)
    step = spot * 1e-4
    slope = (
        value(spot + step, strike, left, vol) - value(spot - step, strike, left, vol)
    ) / (2 * step)
    assert -slope == pytest.approx(delta, abs=1e-3)


def test_value_far_from_the_strike() -> None:
    # Worked out with 100 digits by another agent.
    found = value(53_650, 50_000, 8 / 8760, 0.30)
    assert found == pytest.approx(2.266671241422e-13, rel=1e-8, abs=0)


@pytest.mark.parametrize(
    ("cash", "strike", "quantity"),
    [(900, 30_000, 0.03), (999, 33_300, 0.03), (899.99, 30_000, 0.02)],
)
def test_an_exact_lot_counts(cash: float, strike: float, quantity: float) -> None:
    sale = sell(put(strike), SOLD, 50_000, 1, cash, 0.01)
    assert sale is not None and sale.quantity == quantity


def test_value_at_delivery() -> None:
    with pytest.raises(ValueError, match="time_left"):
        value(80, 90, math.nan, 0.5)
    assert value(80, 90, 0, 0.5) == 10
    assert value(95, 90, 0, 0.5) == 0


def test_rising_needs_more_than_level() -> None:
    assert rising([100.0] * 28 + [100.01])
    assert not rising([100.0] * 29)
    assert not rising([100.0, *[500.0] * 27, 99.0])
    with pytest.raises(ValueError, match="29"):
        rising([100.0] * 28)
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="close"):
            rising([bad, *[100.0] * 28])


def test_expiry_is_the_next_friday_morning() -> None:
    assert expiry_after(FRIDAY) == EXPIRY
    with pytest.raises(ValueError, match="Friday"):
        expiry_after(FRIDAY + timedelta(days=1))
    assert years(SOLD, EXPIRY) == pytest.approx((6 + 4 / 24) / 365)
    assert years(EXPIRY, SOLD) == 0


def test_choice_of_contract() -> None:
    later = put(91, "LATER", EXPIRY + timedelta(days=7))
    listed = [put(k, str(k)) for k in (80, 85, 95, 100, 110)]
    chosen = choose([later, *listed], EXPIRY, 91, 100)
    assert chosen is not None and chosen.strike == 95
    # An exact tie in logs takes the lower strike.
    tie = choose([put(100), put(81)], EXPIRY, 90, 120)
    assert tie is not None and tie.strike == 81
    # A put at or above the price is never sold, even when nothing else is listed.
    assert choose([put(100), put(120)], EXPIRY, 91, 100) is None
    assert choose([], EXPIRY, 91, 100) is None


def test_fees_are_capped() -> None:
    assert sale_fee(100_000, 1000) == pytest.approx(30)
    assert sale_fee(100_000, 100) == 12.5
    assert delivery_fee(100_000, 1000) == pytest.approx(15)
    assert delivery_fee(100_000, 0) == 0


def test_sale_and_delivery() -> None:
    sale = sell(put(90), SOLD, 100, 1, 900)
    assert sale is not None
    assert sale.quantity == 10
    assert sale.income == pytest.approx(10 * (1 - 0.03))
    assert sale.cost(95) == 0
    assert sale.cost(90) == 0
    assert sale.cost(80) == pytest.approx(10 * (10 + 0.012))
    assert sell(put(90), SOLD, 100, 1, 0) is None


@pytest.mark.parametrize(
    "change",
    [
        {"premium": 0.0},
        {"premium": math.nan},
        {"premium": 90.0},
        {"spot": -1.0},
        {"cash": math.inf},
        {"sold": EXPIRY},
    ],
)
def test_bad_sales_are_refused(change: dict[str, object]) -> None:
    good: dict[str, object] = {"sold": SOLD, "spot": 100.0, "premium": 1.0}
    with pytest.raises(ValueError, match="must be|cannot be"):
        sell(put(), **{**good, "cash": 900.0, **change})  # type: ignore[arg-type]


def test_bad_contracts_are_refused() -> None:
    with pytest.raises(ValueError, match="strike"):
        put(-1)
    with pytest.raises(ValueError, match="UTC"):
        put(expiry=datetime(2030, 1, 11, 8))
    with pytest.raises(ValueError, match="delta"):
        strike_for(100, 0.1, 0.5, 1)


@given(st.floats(0.01, 1e6), st.floats(0, 1e7), st.floats(1, 1e6))
def test_lots_round_down(cash: float, settled: float, spot: float) -> None:
    sale = sell(put(spot * 0.9), SOLD, spot, spot / 100, cash, 0.01)
    if sale is None:
        assert cash / (spot * 0.9) < 0.01
    else:
        assert sale.quantity * sale.put.strike <= cash * (1 + 1e-12)
        assert cash / sale.put.strike - sale.quantity < 0.01 * (1 + 1e-9)
        assert round(sale.quantity * 100) / 100 == sale.quantity


@given(st.floats(0.01, 1e6), st.floats(0, 1e7), st.floats(1, 1e6))
def test_covered_seller_cannot_lose_more_than_cash(
    cash: float, settled: float, spot: float
) -> None:
    strike = spot * 0.9
    sale = sell(put(strike), SOLD, spot, spot / 100, cash)
    assert isinstance(sale, Sale)
    left = cash + sale.income - sale.cost(max(settled, 1e-9))
    # Near zero the delivery fee is tiny, and the premium is larger.
    assert left > 0


def week(
    n: int, sold: Put | None, settled: float, marks: tuple[float | None, ...]
) -> Offer:
    at = SOLD + timedelta(days=7 * n)
    return Offer(sold, at, 100, 1, settled, marks)


def test_replay_by_hand() -> None:
    first = put(90)
    third = put(90, "Q", EXPIRY + timedelta(days=14))
    result = replay(
        [
            week(0, first, 95, (2.0, 0.5)),
            week(1, None, 1, (0.0, 0.0)),
            week(2, third, 80, (5.0, 9.0)),
        ]
    )
    earn = (1 - 0.03) / 90
    lose = earn - 10.012 / 90
    assert result.weekly == pytest.approx((earn, 0, lose))
    assert (result.sales, result.paid_out) == (2, 1)
    assert result.daily[0] == pytest.approx(earn - 2 / 90)
    assert math.prod(1 + x for x in result.daily) == pytest.approx(
        math.prod(1 + x for x in result.weekly)
    )


@pytest.mark.parametrize("mark", [math.nan, math.inf, -0.01, 90.01])
def test_impossible_marks_are_refused(mark: float) -> None:
    with pytest.raises(ValueError, match="zero to its strike"):
        replay([week(0, put(90), 95, (mark,))])


def test_a_close_before_the_sale_earns_nothing() -> None:
    result = replay([week(0, put(90), 95, (None, 2.0))])
    earn = (1 - 0.03) / 90
    assert result.daily[0] == 0
    assert result.daily[1] == pytest.approx(earn - 2 / 90)
    assert result.weekly == pytest.approx((earn,))


@pytest.mark.parametrize(
    ("settled", "left"), [(40_000, 801.665), (49_999, 1001.7625), (50_000, 1001.785)]
)
def test_hand_calculation(settled: float, left: float) -> None:
    """A $1,000 sale of a 50,000 put for 0.002 coins at 51,000."""
    sale = sell(put(50_000), SOLD, 51_000, 0.002 * 51_000, 1000)
    assert sale is not None
    assert 1000 + sale.income == pytest.approx(1001.785)
    assert 1000 + sale.income - sale.cost(settled) == pytest.approx(left)


def test_replay_refuses_an_overlap() -> None:
    long = put(90, "L", EXPIRY + timedelta(days=7))
    with pytest.raises(ValueError, match="before the one before"):
        replay([week(0, long, 95, ()), week(1, put(90), 95, ())])
    with pytest.raises(ValueError, match="Nothing"):
        Replay((), (), 0, 0)


def test_measures() -> None:
    assert growth([0.1, 0.1], 2) == pytest.approx(0.21)
    assert growth([-1.0, 0.5], 2) == -1
    assert drawdown([0.1, -0.5, 0.2, 0.1]) == pytest.approx(-0.5)
    assert drawdown([0.1]) == 0
    assert sortino([0.1, 0.2], 1) is None
    assert sortino([0.1, -0.1, 0.3], 1) == pytest.approx(0.1 / (0.1 / math.sqrt(3)))
