"""Independent legal trade enumeration for the offline hindsight diagnostic."""

from decimal import Decimal
from itertools import combinations, product

import numpy as np
import pytest
from numpy.typing import NDArray

from signal_foundry.trading.pace.ceiling import best_curve, block_curve


def _enumerate(
    opens: NDArray[np.float64], limit: int, fee_bps: int
) -> tuple[float, ...]:
    """Try every ordered subset of fill minutes and every assignment of stocks."""
    names, minutes = opens.shape
    rate = Decimal(fee_bps) / 10_000
    results = [Decimal(0)]
    for trips in range(1, limit + 1):
        best = results[-1]
        for times in combinations(range(minutes), 2 * trips):
            for stocks in product(range(names), repeat=trips):
                total = Decimal(0)
                for j, symbol in enumerate(stocks):
                    buy = opens[symbol, times[2 * j]]
                    sell = opens[symbol, times[2 * j + 1]]
                    if not (0 < buy <= 100 and 0 < sell <= 100):
                        break
                    a, b = Decimal(str(buy)), Decimal(str(sell))
                    total += b - a - (a + b) * rate
                else:
                    best = max(best, total)
        results.append(best)
    return tuple(map(float, results))


@pytest.mark.parametrize("fee", [0, 1, 10, 47, 9999])
def test_every_cap_matches_exhaustive_trade_lists(fee: int) -> None:
    rng = np.random.default_rng(39)
    prices = [np.nan, 1e-8, 0.07801234, 1.9, 40.0, 65.98, 100.0, 100.00000001]
    for names in range(1, 4):
        for minutes in range(2, 9):
            opens = rng.choice(prices, size=(names, minutes))
            expected = _enumerate(opens, 4, fee)
            assert best_curve(opens, 4, fee_bps=fee) == expected
            assert best_curve(opens[::-1], 4, fee_bps=fee) == expected


def test_one_position_and_strictly_later_reuse_across_stocks() -> None:
    opens = np.array([[1, 5, 6, np.nan], [np.nan, 1, 2, 6]])
    # The two best single trades overlap. Sell the first at 5, then buy
    # the second at 2 one minute later. Buying at 1 at the sale is illegal.
    assert best_curve(opens, 3, fee_bps=0) == (0.0, 5.0, 8.0, 8.0)
    assert best_curve(opens, 2) == (0.0, 4.993, 7.986)
    assert best_curve(opens, 0) == (0.0,)
    assert best_curve(np.array([[1, np.nan], [np.nan, 100]]), 1) == (0.0, 0.0)


def test_missing_and_over_cap_prices_can_be_crossed_but_never_filled() -> None:
    with np.errstate(all="raise"):
        opens = np.array([[1.0, np.nan, 100.01, np.finfo(float).max, 100.0]])
        assert best_curve(opens, 2) == (0.0, 98.899, 98.899)
    for day in (
        np.full((2, 5), np.nan),
        np.array([[5.0, 4.0, 3.0]]),
        np.array([[5.0, 101.0]]),
        np.array([[50.0, 50.09]]),
    ):
        assert best_curve(day) == (0.0,) * 46


def test_both_fees_preserve_a_single_trillionth_of_a_dollar() -> None:
    day = np.array([[0.00004999, 0.00005000]])
    assert best_curve(day, 1, fee_bps=1) == (0.0, 1e-12)
    assert best_curve(day, 1, fee_bps=2) == (0.0, 0.0)
    assert best_curve(np.array([[1e-8, 100.0]]), 1, fee_bps=9999) == (
        0.0,
        0.009999980001,
    )


def test_full_grid_and_budget_do_not_overflow_or_mutate_inputs() -> None:
    day = np.tile([1e-8, 100.0], (15, 195))
    day.flags.writeable = False
    expected = tuple(k * 9_999_999_999 / 10**8 for k in range(46))
    assert best_curve(day, fee_bps=0) == expected
    assert block_curve((expected,) * 5) == expected


def test_recover_exact_units_from_a_large_daily_float() -> None:
    # Rounding the binary64 product of this value and 10**12 would add one
    # unit, even though the original integer can be recovered unambiguously.
    day = np.tile([1e-8, 100.0], (1, 41))
    day[0, -2] = 3e-8
    curve = best_curve(day, fee_bps=1)
    assert curve[41] == 4099.589999569957
    assert block_curve((curve,)) == curve


def test_one_shared_budget_can_favor_multiple_trips_on_the_same_day() -> None:
    first = best_curve(np.array([[1.0, 10.0, 2.0, 10.0]]), 3, fee_bps=0)
    second = best_curve(np.array([[70.0, 73.0]]), 3, fee_bps=0)
    assert first[1] + second[1] == 12.0
    assert block_curve((first, second)) == (0.0, 9.0, 17.0, 20.0)
    assert block_curve(((0.0,), (0.0,))) == (0.0,)
    # No overnight trade can use yesterday's low and today's high.
    flat = tuple(best_curve(np.full((1, 2), v), 2) for v in (1.0, 100.0))
    assert block_curve(flat) == (0.0, 0.0, 0.0)


def test_block_matches_all_allocations_at_every_cap() -> None:
    rng = np.random.default_rng(47)
    days = tuple(
        _enumerate(np.round(rng.uniform(1, 100, size=(2, 7)), 8), 3, 17)
        for _ in range(4)
    )
    expected = []
    for cap in range(4):
        scores = (
            sum(Decimal(str(day[k])) for day, k in zip(days, allocation, strict=True))
            for allocation in product(range(cap + 1), repeat=len(days))
            if sum(allocation) <= cap
        )
        expected.append(float(max(scores)))
    assert block_curve(days) == block_curve(days[::-1]) == tuple(expected)


@pytest.mark.parametrize(
    "opens",
    [
        [[1.0, 2.0]],
        np.ones((1, 2), dtype=np.float32),
        np.ones((1, 2), dtype=object),
        np.ma.array([[1.0, 2.0]], mask=[[False, True]]),
        np.ones(2),
        np.ones((1, 2, 1)),
        np.ones((0, 2)),
        np.ones((16, 2)),
        np.ones((1, 1)),
        np.ones((1, 391)),
    ],
)
def test_reject_invalid_price_grids(opens: NDArray[np.float64]) -> None:
    with pytest.raises(ValueError, match="grid"):
        best_curve(opens)


@pytest.mark.parametrize("price", [np.inf, -np.inf, -1.0, 0.0, 1e-9, 1.123456789])
def test_invalid_opens_rejected_even_for_zero_budget(price: float) -> None:
    with pytest.raises(ValueError, match="positive|decimal"):
        best_curve(np.array([[price, 80.0]]), 0)


@pytest.mark.parametrize("limit", [-1, 46, True, 2.0])
def test_invalid_trip_cap(limit: int) -> None:
    with pytest.raises(ValueError, match="limit"):
        best_curve(np.ones((1, 2)), limit)


@pytest.mark.parametrize("fee", [-1, 10_000, False, 10.0])
def test_invalid_fee(fee: int) -> None:
    with pytest.raises(ValueError, match="fee"):
        best_curve(np.ones((1, 2)), fee_bps=fee)


@pytest.mark.parametrize(
    "curves",
    [
        (),
        ((0.0,),) * 6,
        [(0.0,)],
        ([0.0],),
        ((),),
        ((0.0,) * 47,),
        ((0.0,), (0.0, 1.0)),
        ((1.0,),),
        ((0.0, -1.0),),
        ((0.0, 100.01),),
        ((0.0, True),),
        ((0.0, np.inf),),
        ((0.0, np.nan),),
        ((0.0, 1e-13),),
        ((0.0, 1.0, 0.5),),
    ],
)
def test_invalid_daily_curves(curves: tuple[tuple[float, ...], ...]) -> None:
    with pytest.raises(ValueError):
        block_curve(curves)
