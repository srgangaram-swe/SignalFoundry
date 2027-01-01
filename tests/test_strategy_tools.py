"""Mixing, carry, support lines and co-movement on invented numbers only."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from typing import Any

import numpy as np
import pytest

from signal_foundry.trading import carry, comovement, mixing, support
from signal_foundry.trading.carry import CarryError, Hours, replay
from signal_foundry.trading.comovement import ComovementError
from signal_foundry.trading.mixing import MixError, blend, weigh
from signal_foundry.trading.support import SupportError

Array = mixing.Array


def _grid(parts: int, cap: float, steps: int = 20) -> Array:
    """Every mix in steps of one part in ``steps``."""
    top = round(cap * steps)
    rows = [w for w in product(range(top + 1), repeat=parts) if sum(w) == steps]
    return np.array(rows) / steps


@pytest.mark.parametrize("seed", range(12))
def test_no_mix_on_a_grid_beats_the_solution(seed: int) -> None:
    g = np.random.default_rng(seed)
    parts = 2 + seed % 3
    past = g.normal(g.normal(0.001, 0.002, parts), g.uniform(0.003, 0.05, parts))
    past = past + g.normal(0, 0.02, (365, parts)) @ g.uniform(0.2, 1, (parts, parts))
    cap, s, mu = 0.6, mixing.shrunk(past), past.mean(0)
    grid = _grid(parts, cap)
    risks = np.einsum("ij,jk,ik->i", grid, s, grid)
    calm = mixing.lowest_variance(s, cap)
    assert calm.sum() == pytest.approx(1) and 0 <= calm.min() <= calm.max() <= cap
    assert calm @ s @ calm <= risks.min() * (1 + 1e-9)
    best = mixing.best_ratio(mu, s, cap)
    ratios = grid @ mu / np.sqrt(risks)
    if best.any():
        assert best.sum() == pytest.approx(1) and best.max() <= cap + 1e-12
        assert best @ mu / np.sqrt(best @ s @ best) >= ratios.max() - 1e-9
    else:
        assert ratios.max() <= 0


def test_known_answers() -> None:
    risk = np.diag([0.01, 0.04])
    assert mixing.lowest_variance(risk, 1.0) == pytest.approx([0.8, 0.2])
    assert mixing.lowest_variance(risk, 0.6) == pytest.approx([0.6, 0.4])
    assert mixing.best_ratio(np.array([0.01, 0.01]), risk, 1.0) == pytest.approx(
        [0.8, 0.2]
    )
    # A gain of 2 capped at 60% cannot pay for the loss of 3 in the other 40%.
    assert not mixing.best_ratio(np.array([0.02, -0.03]), np.eye(2), 0.6).any()
    assert mixing.best_ratio(np.array([0.02, -0.02]), np.eye(2), 0.6).any()
    assert mixing.lowest_variance(np.eye(1), 1.0) == pytest.approx([1.0])


@pytest.mark.parametrize(
    ("covariance", "cap", "message"),
    [
        (np.eye(9), 0.6, "1 to 8"),
        (np.ones((2, 3)), 0.6, "square"),
        (np.array([[1.0, 0.5], [0.0, 1.0]]), 0.6, "symmetric"),
        (np.eye(2), 0.4, "cap"),
        (np.ones((2, 2)), 0.6, "positive definite"),
        (np.full((2, 2), np.nan), 0.6, "finite"),
    ],
)
def test_impossible_inputs_are_refused(
    covariance: Array, cap: float, message: str
) -> None:
    with pytest.raises(MixError, match=message):
        mixing.lowest_variance(covariance, cap)


def test_averages_are_checked_and_an_unproved_answer_is_refused() -> None:
    for average in (np.array([1.0]), np.array([1.0, np.nan])):
        with pytest.raises(MixError, match="average"):
            mixing.best_ratio(average, np.eye(2), 0.6)
    with pytest.raises(MixError, match="precision"):
        mixing._proved(1e-3, 1.0)


def test_schemes_start_equal_and_change_once_there_is_history() -> None:
    g = np.random.default_rng(1)
    past = g.normal(0.001, [0.01, 0.03], (400, 2))
    for scheme in mixing.SCHEMES:
        assert weigh(scheme, past[:59], 0.6) == pytest.approx([0.5, 0.5])
    assert weigh("calm", past[:60], 0.6)[0] > 0.6
    assert weigh("lowest_variance", past[:364], 0.6) == pytest.approx([0.5, 0.5])
    assert weigh("lowest_variance", past, 0.6) == pytest.approx([0.6, 0.4])
    assert weigh("best_ratio", past, 0.6).sum() == pytest.approx(1)
    past[:, 0] = 0  # A strategy that never traded has no risk to divide by.
    assert weigh("calm", past, 0.6) == pytest.approx([0.0, 1.0])
    assert weigh("calm", past * 0, 0.6) == pytest.approx([0.5, 0.5])


def test_an_account_adds_up_by_hand() -> None:
    returns = np.array([[0.10, 0.0], [0.0, 0.0], [0.0, 0.20]])
    mix = blend(returns, {2}, "equal", fee=0.01)
    # 0.55 and 0.50 become two equal shares. Moving 0.025 out and in costs 0.0005.
    assert mix.returns[:2] == pytest.approx([0.05, 0.0])
    assert mix.returns[2] == pytest.approx((1.05 - 0.0005) * 1.1 / 1.05 - 1)
    assert mix.moved == pytest.approx(0.05 / 1.05)
    assert [n for n, _ in mix.weights] == [0, 2]
    still = blend(returns, set(), "equal")
    assert np.prod(1 + still.returns) == pytest.approx((1.1 + 1.2) / 2)


@pytest.mark.parametrize("scheme", mixing.SCHEMES)
def test_later_returns_never_change_earlier_days(scheme: mixing.Scheme) -> None:
    g = np.random.default_rng(2)
    returns = g.normal(0.0005, [0.01, 0.02, 0.03], (600, 3))
    moves = set(range(0, 600, 28))
    spoiled = returns.copy()
    spoiled[500:] = g.normal(-0.01, 0.1, (100, 3))
    a, b = blend(returns, moves, scheme), blend(spoiled, moves, scheme)
    assert np.array_equal(a.returns[:500], b.returns[:500])
    known = [n for n, _ in a.weights if n <= 500]
    assert all(
        np.array_equal(x[1], y[1])
        for x, y in zip(a.weights[: len(known)], b.weights, strict=False)
    )


def test_cash_and_ruin_end_quietly() -> None:
    falling = np.full((800, 2), -0.001) + np.random.default_rng(3).normal(
        0, 0.0005, (800, 2)
    )
    mix = blend(falling, {400}, "best_ratio")
    assert not mix.weights[-1][1].any() and not mix.returns[400 + 1 :].any()
    gone = blend(np.array([[-1.0, -1.0], [0.5, 0.5]]), {1}, "equal")
    assert gone.returns == pytest.approx([-1.0, 0.0])


@pytest.mark.parametrize(
    "returns",
    [np.zeros(3), np.zeros((0, 2)), np.zeros((3, 9)), np.array([[-1.1, 0.0]])],
)
def test_bad_returns_are_refused(returns: Array) -> None:
    with pytest.raises(MixError):
        blend(returns, set(), "equal")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scheme": "best_raito"}, "Choose one of"),
        ({"scheme": "best_ratio", "cap": 0.4}, "cap"),
        ({"cap": np.nan}, "cap"),
        ({"cap": 1.1}, "cap"),
        ({"moves": [3.1]}, "row number"),
        ({"moves": [True]}, "row number"),
        ({"moves": [-1]}, "outside"),
        ({"moves": [6]}, "outside"),
    ],
)
def test_no_request_is_changed_silently(change: dict[str, Any], message: str) -> None:
    request: dict[str, Any] = {"moves": [2], "scheme": "equal"} | change
    with pytest.raises(MixError, match=message):
        blend(np.zeros((6, 2)), **request)


def test_moves_may_come_from_any_iterable_once() -> None:
    returns = np.random.default_rng(9).normal(0, 0.02, (30, 2))
    moves: Any = iter([np.int64(7), 14])
    once = blend(returns, moves, "equal")
    again = blend(returns, {7, 14}, "equal")
    assert [n for n, _ in once.weights] == [0, 7, 14]
    assert np.array_equal(once.returns, again.returns)


def test_weights_need_usable_history() -> None:
    for past in (np.zeros(3), np.zeros((3, 9)), np.full((70, 2), np.nan)):
        with pytest.raises(MixError):
            weigh("calm", past, 0.6)


@pytest.mark.parametrize(
    "rows", [np.zeros((1, 2)), np.zeros(4), np.zeros((4, 0)), np.full((4, 2), np.nan)]
)
def test_a_covariance_needs_usable_rows(rows: Array) -> None:
    with pytest.raises(MixError):
        mixing.shrunk(rows)


def test_an_account_too_large_for_a_number_is_refused() -> None:
    with pytest.raises(MixError, match="grew beyond"):
        blend(np.full((3, 2), 1e200), [], "equal")


def test_nothing_comes_back_after_a_total_loss() -> None:
    lost = np.array([[-1.0] * 6, [1.0] * 6, [1.0] * 6])
    assert blend(lost, [1, 2], "equal").returns.tolist() == [-1.0, 0.0, 0.0]


def test_rounding_is_not_movement() -> None:
    steady = np.column_stack(
        [np.full(60, 0.01), np.where(np.arange(60) % 2, 0.01, -0.01)]
    )
    assert weigh("calm", steady, 0.6).tolist() == [0.0, 1.0]


def test_a_bad_fee_is_refused() -> None:
    with pytest.raises(MixError, match="fee"):
        blend(np.zeros((3, 2)), set(), "equal", fee=-0.1)


def _hours(count: int = 200, **changes: Array) -> Hours:
    base: dict[str, Array] = {
        "coin": np.full(count, 100.0),
        "contract": np.full(count, 100.0),
        "funding": np.zeros(count),
    } | {k: v for k, v in changes.items() if k != "contract_high"}
    high = changes.get("contract_high", base["contract"])
    even = np.arange(count) % 168 == 0
    return Hours(contract_high=high, even_out=even, **base)


def test_price_cancels_and_funding_is_collected() -> None:
    funding = np.zeros(200)
    funding[8::8] = 0.0001
    path = 100 * np.exp(np.linspace(0, 0.1, 200))
    flat = replay(_hours(funding=funding), coin_fee=0, contract_fee=0)
    assert flat.funding == pytest.approx(24 * 2 / 3 * 0.0001, rel=1e-3)
    assert flat.value[-1] == pytest.approx(1 + flat.funding)
    moved = replay(_hours(coin=path, contract=path), coin_fee=0, contract_fee=0)
    assert moved.value == pytest.approx(np.ones(200)) and moved.lost_at is None


def test_opening_fees_match_a_hand_calculation() -> None:
    path = replay(_hours(), coin_fee=0.004, contract_fee=0.001)
    # Trading q of both costs 0.5 q. Two thirds of what is left is coin.
    quantity = 2 / 3 / (100 + 2 / 3 * 0.5)
    assert path.value[:168] == pytest.approx(np.full(168, 1 - 0.5 * quantity))


def test_a_slow_rise_is_evened_out_and_a_jump_loses_the_margin() -> None:
    steps = np.repeat([100.0, 126.0, 155.0], [50, 50, 100])
    slow = replay(_hours(coin=steps, contract=steps), coin_fee=0, contract_fee=0)
    assert slow.calls >= 1 and slow.lost_at is None
    assert slow.value[-1] == pytest.approx(1)
    spike = np.full(200, 100.0)
    spike[60] = 160.0  # Within the hour the margin is gone, then the price returns.
    lost = replay(_hours(contract_high=spike), coin_fee=0, contract_fee=0)
    assert lost.lost_at == 60 and lost.value[60] == pytest.approx(1)
    assert lost.value[61:] == pytest.approx(np.full(139, 2 / 3))
    gap = np.repeat([100.0, 160.0], [60, 140])
    opened = replay(_hours(contract=gap), coin_fee=0, contract_fee=0)
    assert opened.lost_at == 60 and opened.value[60] == pytest.approx(2 / 3)


def test_the_hour_after_the_last_opening_is_outside_the_test() -> None:
    last, before = np.full(200, 100.0), np.full(200, 100.0)
    last[-1], before[-2] = 200.0, 200.0
    assert (
        replay(_hours(contract_high=last), coin_fee=0, contract_fee=0).lost_at is None
    )
    found = replay(_hours(contract_high=before), coin_fee=0, contract_fee=0)
    assert found.lost_at == 198


def test_trades_wait_for_a_price_in_both_markets() -> None:
    coin, contract = np.full(200, 100.0), np.full(200, 100.0)
    contract[168:171] = np.nan
    coin[100:] = contract[100:] = 110.0
    contract[168:171] = np.nan
    path = replay(_hours(coin=coin, contract=contract), coin_fee=0.01, contract_fee=0)
    drop = np.flatnonzero(np.diff(path.value) < -1e-9) + 1
    assert drop.tolist() == [171]
    # After a loss the coin is also sold only when it trades.
    spike, silent = np.full(200, 100.0), np.full(200, 100.0)
    spike[60], silent[61:64] = 160.0, np.nan
    sold = replay(
        _hours(coin=silent, contract_high=spike), coin_fee=0.5 / 10, contract_fee=0
    )
    assert sold.value[63] > sold.value[64] == sold.value[-1]


@pytest.mark.parametrize("gap", [True, False])
def test_a_margin_call_that_waits_is_still_a_margin_call(gap: bool) -> None:
    path = np.array([1.0, 1.3, 1.3, 1.3])
    coin = np.array([1.0, np.nan if gap else 1.3, 1.3, 1.3])
    hours = Hours(
        coin, path, path, np.array([0, 0, 0, 0.01]), np.arange(4, dtype=np.int64) == 0
    )
    found = replay(hours, coin_fee=0, contract_fee=0)
    assert found.calls == 1 and found.funding == pytest.approx(1 / 150)
    assert found.value[-1] == pytest.approx(151 / 150)


def test_a_path_too_large_for_a_number_is_refused() -> None:
    huge = np.array([1.0, 1e308, 1e308])
    with pytest.raises(CarryError, match="too large"):
        replay(
            Hours(huge, huge, huge, np.array([0, 1e10, 0]), np.ones(3, dtype=np.bool_)),
            coin_fee=0,
            contract_fee=0,
        )


def test_no_opening_value_uses_a_later_price() -> None:
    g = np.random.default_rng(4)
    coin = 100 * np.exp(np.cumsum(g.normal(0, 0.02, 400)))
    contract = coin * np.exp(g.normal(0, 0.002, 400))
    high = contract * np.exp(np.abs(g.normal(0, 0.01, 400)))
    later = [x.copy() for x in (coin, contract, high)]
    for x in later:
        x[300:] *= 3
    later[2][299] *= 3  # The hour after opening 299 is unknown at that opening too.
    a = replay(
        _hours(400, coin=coin, contract=contract, contract_high=high),
        coin_fee=0.004,
        contract_fee=0.001,
    )
    b = replay(
        _hours(400, coin=later[0], contract=later[1], contract_high=later[2]),
        coin_fee=0.004,
        contract_fee=0.001,
    )
    assert np.array_equal(a.value[:300], b.value[:300])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"coin": np.full(3, 100.0)}, "same hours"),
        ({"coin": np.r_[np.nan, np.full(199, 100.0)]}, "first hour"),
        ({"funding": np.r_[np.zeros(199), np.nan]}, "funding"),
        ({"coin": np.r_[np.full(199, 100.0), 0.0]}, "above zero"),
        ({"coin": np.r_[np.full(199, 100.0), np.inf]}, "above zero"),
        ({"contract": np.r_[np.full(199, 100.0), -np.inf]}, "above zero"),
        ({"contract_high": np.full(200, 99.0)}, "under the opening"),
    ],
)
def test_bad_hours_are_refused(change: dict[str, Array], message: str) -> None:
    with pytest.raises(CarryError, match=message):
        _hours(200, **change)


def test_evening_out_must_be_yes_or_no() -> None:
    flat = np.full(5, 100.0)
    unclear: Any = np.full(5, np.nan)
    with pytest.raises(CarryError, match="yes or no"):
        Hours(flat, flat, flat, np.zeros(5), unclear)


def test_a_bad_carry_fee_is_refused() -> None:
    with pytest.raises(CarryError, match="fee"):
        replay(_hours(), coin_fee=0.2, contract_fee=0)


def _channel(days: int = 120, slope: float = 0.004) -> tuple[Array, Array]:
    """A price that swings between two rising lines and touches each one in turn."""
    day = np.arange(days)
    wave = (1 - np.cos(2 * np.pi * day / 12)) / 2
    middle = 4.0 + slope * day + 0.2 * wave
    return np.exp(middle + 0.001), np.exp(middle - 0.001)


def test_the_lines_come_back_where_they_were_drawn() -> None:
    found = support.lines(*_channel())
    assert found is not None
    below, above = found.at(119)
    assert found.slope == pytest.approx(0.004, abs=3e-4)
    assert np.log(below) == pytest.approx(4.0 + 0.004 * 119, abs=0.03)
    assert np.log(above) == pytest.approx(4.2 + 0.004 * 119, abs=0.03)


def test_a_swing_is_unknown_until_three_days_later() -> None:
    price = np.full(40, 10.0) + np.arange(40) * 1e-6
    price[30] = 12.0
    assert 30 not in support.swings(price[:33], price[:33])[0]
    assert 30 in support.swings(price[:34], price[:34])[0]


def test_no_lines_without_clear_swings(monkeypatch: pytest.MonkeyPatch) -> None:
    climb, flat = np.exp(np.linspace(1, 2, 60)), np.full(60, 10.0)
    assert support.lines(climb, climb) is None
    assert support.lines(flat, flat) is None
    # Swing highs under the swing lows leave no strip between them.
    high, low = _channel()
    tops, bottoms = support.swings(high, low)
    monkeypatch.setattr(support, "swings", lambda *_: (bottoms, tops))
    assert support.lines(high, low) is None


def test_lines_and_swings_refuse_what_has_no_meaning() -> None:
    with pytest.raises(SupportError, match="beyond any price"):
        support.Lines(1, 2, 10).at(100)
    with pytest.raises(SupportError, match="beyond any price"):
        support.Lines(1, 2, float("nan")).at(1)
    with pytest.raises(SupportError, match="at least one day"):
        support.swings(*_channel(), side=0)
    half: Any = 1.5
    with pytest.raises(SupportError, match="at least one day"):
        support.swings(*_channel(), side=half)
    table = np.random.default_rng(1).normal(size=(9, 2))
    for wrong in ({"lag": half}, {"leader": half}):
        with pytest.raises(ComovementError, match="whole numbers"):
            comovement.follows(table, **wrong)
    with pytest.raises(ComovementError, match="whole number"):
        comovement.absorbed(table, half)


def test_the_machine_matches_the_textbook_answer() -> None:
    points = np.array([[0.0, 1.0], [2.0, 1.0], [0.0, -1.0], [2.0, -1.0]])
    weights, offset = support.separate(points, np.array([True, True, False, False]))
    assert weights == pytest.approx([0, 1], abs=1e-8)
    assert offset == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize("seed", range(20))
def test_no_nearby_strip_is_cheaper(seed: int) -> None:
    g = np.random.default_rng(seed)
    high = np.arange(24) < 5 + seed % 12
    points = g.normal(size=(24, 2)) + np.where(high, 0.7, -0.7)[:, None]
    weights, offset = support.separate(points, high)
    most = np.where(high, 12 / high.sum(), 12 / (~high).sum())

    def cost(w: Array, b: float) -> float:
        miss = np.maximum(0, 1 - np.where(high, 1, -1) * (points @ w + b))
        return float(w @ w / 2 + most @ miss)

    least = cost(weights, offset)
    for size in (1e-3, 1e-2, 0.3):
        for _ in range(50):
            near = weights + g.normal(0, size, 2)
            assert cost(near, offset + float(g.normal(0, size))) >= least - 1e-6


@pytest.mark.parametrize(
    ("points", "high"),
    [
        (np.zeros((4, 2)), np.ones(4, dtype=np.bool_)),
        (np.zeros((4, 2)), np.zeros(4, dtype=np.bool_)),
        (np.zeros((4, 2)), np.ones(3, dtype=np.bool_)),
        (np.zeros((4, 2)), np.ones(4)),
        (np.zeros(4), np.ones(4, dtype=np.bool_)),
        (np.full((4, 2), np.nan), np.arange(4) < 2),
        (np.zeros((1001, 2)), np.arange(1001) < 2),
        (1e160 * np.array([[1.0, 1.0], [1.0, -1.0]]), np.array([True, False])),
        (np.zeros((4, 0)), np.arange(4) < 2),
    ],
)
def test_the_machine_refuses_unusable_points(points: Array, high: Any) -> None:
    with pytest.raises(SupportError):
        support.separate(points, high)


def test_prices_are_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    high, low = _channel()
    long = np.full(501, 10.0)
    for bad in (
        (high[:-1], low),
        (low, high),
        (high * np.nan, low),
        (high * 0, low),
        (long, long),
    ):
        with pytest.raises(SupportError):
            support.lines(*bad)
    monkeypatch.setattr(support, "STEPS", 1)
    with pytest.raises(SupportError, match="precision"):
        support.lines(high, low)


def test_coins_that_share_one_driver_are_fully_absorbed() -> None:
    g = np.random.default_rng(6)
    driver = g.normal(0, 0.03, (300, 1))
    assert comovement.absorbed(np.hstack([driver, 2 * driver, -driver])) > 0.999
    assert comovement.absorbed(g.normal(size=(5000, 10))) < 0.25
    assert comovement.absorbed(g.normal(size=(50, 2))) == pytest.approx(1)


def test_turbulence_sees_size_and_broken_ties() -> None:
    g = np.random.default_rng(7)
    shared = g.normal(0, 0.03, (400, 1))
    past = shared + g.normal(0, 0.003, (400, 2))
    together = comovement.turbulence(np.vstack([past, [0.03, 0.03]]))
    apart = comovement.turbulence(np.vstack([past, [0.03, -0.03]]))
    crash = comovement.turbulence(np.vstack([past, [-0.3, -0.3]]))
    assert together < 1.5 < apart < crash


def test_a_follower_is_found_only_at_its_own_lag() -> None:
    g = np.random.default_rng(8)
    leader = g.normal(size=500)
    follower = np.r_[0.0, leader[:-1]] + g.normal(0, 0.1, 500)
    table = np.column_stack([leader, follower])
    assert comovement.follows(table)[1] > 0.95
    assert abs(comovement.follows(table, lag=0)[1]) < 0.15
    assert comovement.follows(table, lag=0)[0] == pytest.approx(1)


@pytest.mark.parametrize(
    "measure",
    [
        lambda: comovement.absorbed(np.zeros((2, 3))),
        lambda: comovement.absorbed(np.zeros((9, 3))),
        lambda: comovement.absorbed(np.random.default_rng(1).normal(size=(9, 3)), 4),
        lambda: comovement.absorbed(np.full((9, 3), np.nan)),
        lambda: comovement.turbulence(
            np.vstack([np.random.default_rng(1).normal(size=(9, 2)), [np.nan, 0]])
        ),
        lambda: comovement.follows(np.random.default_rng(1).normal(size=(9, 2)), lag=8),
        lambda: comovement.turbulence(
            np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1e199, 0.0]])
        ),
        lambda: comovement.absorbed(np.column_stack([np.full(9, 0.1), np.arange(9.0)])),
        lambda: comovement.absorbed(
            np.column_stack([1e-200 * np.arange(9.0), np.arange(9.0)])
        ),
    ],
)
def test_measures_refuse_what_they_cannot_answer(
    measure: Callable[[], object],
) -> None:
    with pytest.raises(ComovementError):
        measure()


@pytest.mark.parametrize("parts", [2, 3, 4])
def test_caps_near_reciprocals_preserve_the_flat_solution(parts: int) -> None:
    # A nearly full set of capped parts used to make a different face singular.
    cap = float(np.nextafter(1 / parts, 0))
    count = parts + 2
    expected = np.full(count, 1 / count)
    for scale in [1e-280, 1.0, 1e300]:
        risk = np.eye(count) * scale
        values = mixing.best_ratio(np.ones(count), risk, cap)
        assert values == pytest.approx(expected, abs=1e-12)
        assert mixing.lowest_variance(risk, cap) == pytest.approx(expected, abs=1e-12)


def test_the_solver_does_not_issue_an_unchecked_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for matrix in (np.zeros((2, 2)), np.array(1.0)):
        with pytest.raises(MixError):
            mixing.lowest_variance(matrix, 0.6)
    assert not mixing.best_ratio(np.zeros(2), np.eye(2), 0.6).any()
    monkeypatch.setattr(mixing, "_cases", lambda _: iter(()))
    with pytest.raises(MixError, match="precision"):
        mixing.best_ratio(np.ones(2), np.eye(2), 0.6)
    with pytest.raises(MixError, match="precision"):
        mixing.lowest_variance(np.eye(2), 0.6)


def test_both_optimizers_on_the_largest_supported_mix() -> None:
    cap = float(np.nextafter(0.5, 0))
    expected = np.full(8, (1 - cap) / 7)
    expected[0] = cap
    # The gradient at the capped part is smaller than at the seven free
    # parts. Taking weight away from it can only increase variance.
    diagonal = 1 / expected
    diagonal[0] *= 0.5
    result = mixing.lowest_variance(np.diag(diagonal), cap)
    assert result == pytest.approx(expected, abs=1e-11)

    # Plant a ratio optimum with one capped and one absent strategy.
    # For every feasible v, offset.v <= offset.w. Hence mu.v <= w'Sv
    # and Cauchy-Schwarz bounds the ratio by sqrt(w'Sw), attained at w.
    w = np.array([cap, 0.0] + [(1 - cap) / 6] * 6)
    offset = np.array([0.5, -0.5] + [0.0] * 6)
    factors = np.random.default_rng(12).normal(size=(3, 8))
    cov = np.eye(8) + factors.T @ factors
    mu = cov @ w + offset - offset @ w
    result = mixing.best_ratio(mu, cov, cap)
    assert result == pytest.approx(w, abs=1e-11)
    assert result.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all((0 <= result) & (result <= cap))


def test_nearly_flat_is_different_from_flat() -> None:
    # Squaring 1e-180 in a naive standard deviation underflows to zero.
    rows = np.array([[0.0, 0.0], [1e-180, 2e-180]] * 30)
    assert weigh("calm", rows, 0.6) == pytest.approx([2 / 3, 1 / 3])
    rows[::2, 0], rows[1::2, 0] = 0.0, np.nextafter(0.0, 1.0)
    with pytest.raises(MixError, match="variation"):
        weigh("calm", rows, 0.6)


def test_rebalances_read_at_most_one_year_and_only_earlier_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daily = np.random.default_rng(4).normal(0, 0.01, (900, 2))
    days = (0, 31, 365, 366, 745, 899)
    seen = []

    def observe(scheme: mixing.Scheme, past: Array, cap: float) -> Array:
        day = days[len(seen)]
        assert np.array_equal(past, daily[max(0, day - 365) : day])
        seen.append(len(past))
        return weigh(scheme, past, cap)

    monkeypatch.setattr(mixing, "weigh", observe)
    result = blend(daily, days, "lowest_variance")
    assert [day for day, _ in result.weights] == list(days)
    assert seen == [0, 31, 365, 365, 365, 365]


def test_reject_repeated_moves_and_a_numeric_flag() -> None:
    rows = np.zeros((3, 2))

    def repeating():
        yield 1
        yield 1
        pytest.fail("Stop consuming the schedule at the first duplicate")

    with pytest.raises(MixError, match="one move"):
        blend(rows, repeating(), "equal")
    with pytest.raises(MixError, match="cap"):
        blend(rows, [], "equal", cap=True)


def test_extreme_paths_fail_without_a_nonfinite_summary() -> None:
    with pytest.raises(MixError):
        mixing.shrunk(np.array([[1.0, 1.0], [1.0, 2.0]]) * 1e160)
    with pytest.raises(MixError, match="grew beyond"):
        blend(np.full((60, 2), 1e6), [], "equal")
    with pytest.raises(MixError):
        weigh("equal", np.full((3, 2), -2.0), 0.6)
    # Cash after a forced sale must never hide an unrepresentable payment.
    hours = Hours(
        np.ones(2),
        np.full(2, 10.0),
        np.full(2, 10.0),
        np.array([0.0, -1e308]),
        np.ones(2, dtype=bool),
    )
    with pytest.raises(CarryError, match="too large"):
        replay(hours, coin_fee=0, contract_fee=0)
    # At one dollar the hedge owns less than one coin, so even this
    # extreme price is representable. At ten cents it owns over six.
    for start in (1.0, 0.1):
        price = np.array([start, 1e308, 1e308])
        contract = np.full(3, start)
        scenario = Hours(
            price, contract, contract, np.zeros(3), np.array([True, False, False])
        )
        if start == 1.0:
            path = replay(scenario, coin_fee=0, contract_fee=0)
            assert path.value[-1] == pytest.approx(1e308 * (2 / 3))
        else:
            with pytest.raises(CarryError, match="too large"):
                replay(scenario, coin_fee=0, contract_fee=0)


def test_standalone_helpers_reject_inconsistent_data_and_switches() -> None:
    table = np.arange(12.0).reshape(4, 3)
    with pytest.raises(ComovementError):
        comovement.follows(table, leader=True)
    with pytest.raises(ComovementError):
        comovement.absorbed(table, False)
    with pytest.raises(ComovementError):
        comovement.turbulence(np.array(0.0))
    with pytest.raises(SupportError):
        support.separate(np.array(0.0), np.array([True]))
    with pytest.raises(SupportError):
        support.swings(np.array([1.0, 2.0, np.nan, 1.0]), np.ones(4), 1)
    with pytest.raises(SupportError):
        support.swings(np.ones(3), np.ones(4), 1)
    with pytest.raises(SupportError):
        support.swings(np.ones(4), np.ones(4), True)
    with pytest.raises(SupportError):
        support.Lines(1, np.nan, 1).at(1)
    with pytest.raises(SupportError):
        support.Lines(1, 2, 0).at(-1)
    assert support.lines(np.ones(40), np.ones(40)) is None


def test_limits_match_the_written_rules() -> None:
    assert (carry.CALL, carry.LOST, mixing.CALM_DAYS, support.SIDE) == (
        0.2,
        0.05,
        60,
        3,
    )
