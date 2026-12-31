"""Independent legal trade enumeration for the offline hindsight diagnostic."""

from decimal import Decimal
from itertools import combinations, product

import numpy as np
import pytest
from numpy.typing import NDArray

from signal_foundry.trading.pace.ceiling import best_curve, block_curve, scheduled_curve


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


def _clock_example(stocks: int = 1) -> NDArray[np.float64]:
    day = np.full((stocks, 390, 5), 20.0)
    day[:, :, 0] = 101  # No executable opens unless a test supplies them.
    return day


def _trip_lists(day: NDArray[np.float64], fee: int) -> tuple[float, ...]:
    """Exhaustive lists over a sparse grid, with decimal arithmetic."""
    trades = []
    for series in day:
        for buy in range(66, 366):
            start = series[buy, 0]
            if not start <= 100:
                continue
            if (
                not np.isfinite(series[buy - 66 : buy - 1]).all()
                or series[buy - 2, 3] > 90
            ):
                continue
            for sell in (buy + 5, buy + 15):
                end = series[sell, 0]
                if end <= 100 and np.isfinite(series[buy:sell, 2]).all():
                    a, b = Decimal(str(start)), Decimal(str(end))
                    net = b - a - (a + b) * fee / 10_000
                    if net > 0:
                        trades.append((buy - 1, sell, net))
    assert len(trades) <= 15
    best = [Decimal(0)] * 46
    for count in range(1, len(trades) + 1):
        for subset in combinations(sorted(trades), count):
            if all(t[1] < u[0] for t, u in zip(subset, subset[1:], strict=False)):
                best[count] = max(best[count], sum(s[2] for s in subset))
    return tuple(float(max(best[: i + 1])) for i in range(46))


@pytest.mark.parametrize("fee", [0, 10, 9999])
def test_scheduled_curve_matches_exhaustive_lists_and_symbol_permutations(
    fee: int,
) -> None:
    rng = np.random.default_rng(3902)
    for _ in range(15):
        day = _clock_example(2)
        clocks = [66, 71, 72, 73, 76, 77, 78, 81, 82, 86]
        day[:, clocks, 0] = rng.choice(
            [np.nan, 100, 1e-8, 4.2, 88.00000001, 101], (2, len(clocks))
        )
        expected = _trip_lists(day, fee)
        assert scheduled_curve(day, fee_bps=fee) == expected
        assert scheduled_curve(day[::-1], fee_bps=fee) == expected
        assert all(
            a <= b
            for a, b in zip(
                expected, best_curve(day[:, :, 0], fee_bps=fee), strict=True
            )
        )


def test_scheduled_clock_includes_both_endpoints_and_waits_after_the_sale() -> None:
    day = _clock_example()
    day[0, [65, 70, 366, 381], 0] = [1, 100, 1, 100]
    assert not any(scheduled_curve(day))
    day[0, [66, 71, 72, 77, 365, 380], 0] = [10, 20, 10, 22, 10, 30]
    # The decision to buy at 72 would be made at 71, when the first sale happens.
    assert scheduled_curve(day, fee_bps=0)[:4] == (0, 20, 32, 32)
    day[0, [73, 78], 0] = [10, 21]
    assert scheduled_curve(day, fee_bps=0)[:5] == (0, 20, 32, 41, 41)
    assert scheduled_curve(day)[3] == pytest.approx(41 - 0.101)


def test_scheduled_needs_history_and_lows_without_the_decision_bar() -> None:
    day = _clock_example()
    day[0, [66, 71], 0] = [90, 100]
    day[0, 64, 3] = 90
    day[0, 65] = np.nan
    day[0, 71, 2] = np.nan
    assert scheduled_curve(day)[-1] == 9.81
    for t, col, value in [
        (0, 4, np.nan),
        (64, 3, 90.01),
        (66, 0, np.nan),
        (66, 2, np.nan),
        (70, 2, np.nan),
        (71, 0, 100.1),
    ]:
        changed = day.copy()
        changed[0, t, col] = value
        assert not any(scheduled_curve(changed))


def test_scheduled_rejects_invalid_inputs_and_handles_dense_boundary() -> None:
    for bad in [
        [],
        np.zeros((4, 390)),
        _clock_example(0),
        _clock_example(16),
        _clock_example().astype("float32"),
        _clock_example()[:, 1:],
        _clock_example()[:, :, :4],
        np.zeros((1, 390, 5)),
        np.full((1, 390, 5), np.inf),
    ]:
        with pytest.raises(ValueError):
            scheduled_curve(bad)
    for bad_fee in [True, -1, 0.5, 10_000]:
        with pytest.raises(ValueError):
            scheduled_curve(_clock_example(), fee_bps=bad_fee)
    day = _clock_example(15)
    day[:, 66:366:7, 0] = 1
    day[:, 71:371:7, 0] = 100
    day.flags.writeable = False
    assert scheduled_curve(day, fee_bps=0) == tuple(min(k, 43) * 99 for k in range(46))
