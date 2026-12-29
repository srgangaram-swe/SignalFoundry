"""Independent references for stock features, timing policies and train splits."""

import statistics
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from foundry_build.policy_fixture import make_fixture
from signal_foundry.boundary import FoundryError
from signal_foundry.trading.policy_lab import boost, engine, execution
from signal_foundry.trading.policy_lab.features import (
    cross_section,
    grid,
    ranks,
    timing_states,
)
from signal_foundry.trading.policy_lab.panel import inputs
from signal_foundry.trading.policy_lab.plan import HURDLE, SLOTS, read_plan


@settings(max_examples=32, deadline=None)
@given(st.lists(st.integers(-4, 4), min_size=1, max_size=15))
def test_midrank_equivalence_and_permutations(values):
    a = np.array(values)
    order = sorted(values)
    answer = [
        statistics.mean(i for i, v in enumerate(order) if v == item) for item in values
    ]
    assert list(ranks(a)) == answer == list(ranks(a[::-1])[::-1])


def test_pooled_relationships_and_unavailable_history():
    rng = np.random.default_rng(9)
    history = rng.uniform(1, 2, (5, 20, 5))
    history[4] = np.nan
    values, prior = cross_section(history, 60)
    returns = np.diff(np.log(history[:4, :, 3])) * 10000
    center = returns.mean(axis=0)
    for i, r in enumerate(returns):
        assert values[i, 8] == pytest.approx(statistics.covariance(r, center) * 18 / 19)
        assert values[i, 9] == pytest.approx(statistics.correlation(r, center))
        assert values[i, 10] == pytest.approx(values[i, 0] - values[:4, 0].mean())
        assert values[i, -3] == pytest.approx(60 / 390)
        assert prior[i] == history[i, -1, 3]
    assert np.isnan(values[-1]).all()
    with pytest.raises(ValueError, match="lookback"):
        cross_section(history[-1:], 60)
    flat = cross_section(np.ones((3, 20, 5)), 20)[0]
    assert np.isfinite(flat).all() and np.all(flat[:, 9] == 0)
    assert np.all(flat[:, 12:15] == 0.5)


def test_state_information_cut_and_execution_telescope():
    d = np.random.default_rng(15).uniform(10, 11, (4, 390, 5))
    old = timing_states(d, 20)
    d[:, 22:, :] *= 2
    new = timing_states(d, 20)
    np.testing.assert_array_equal(new[:, :3], old[:, :3])
    assert not np.array_equal(new[:, 3], old[:, 3])
    x = np.random.default_rng(2).uniform(9, 11, (40, 6))
    pay = execution.rewards(x)
    for k in range(6):
        np.testing.assert_allclose(
            pay[:, :k].sum(axis=1), (x[:, 0] - x[:, k]) * 1.001 * 10000 / x[:, 0]
        )
    with pytest.raises(ValueError):
        execution.rewards(np.zeros_like(x))


def test_known_optimal_stopping_lag_and_no_decisions_after_a_buy():
    x = np.zeros((160, 5, 7))
    x[:, :, 0] = 1
    x[:, :, 1] = np.arange(5) / 4
    rewards = np.tile([-1.0, -1.0, 4.0, -2.0, -3.0], (len(x), 1))
    q, n = execution.learn_q(x, rewards)
    s = int(execution.states(x[0, 0]))
    assert n == 5
    np.testing.assert_allclose(q[:, s], [2, 3, 4, -2, -3])
    # For the deterministic path the Q policy must match exhaustive stopping.
    actor = execution.Actor(np.zeros(7), 0.0, 0, 0.0)
    timing = execution.Timing(q, n, actor, len(x))
    best = int(np.argmax([rewards[0, :k].sum() for k in range(6)]))
    assert timing.delays(x[0]) == (best, 0)
    obs = x[0].copy()
    obs[1] = np.nan
    assert timing.delays(obs) == (5, 0)
    run = execution.sample(x, rewards, np.full(7, -100.0), np.random.default_rng(51))
    assert len(run.returns) == len(x) and not run.wait.any() and run.gain == 0
    all_wait = execution.sample(
        x, rewards, np.full(7, 100.0), np.random.default_rng(50)
    )
    assert len(all_wait.returns) == len(x) * 5 and all_wait.gain == pytest.approx(-3)
    np.testing.assert_allclose(all_wait.returns[:5], [-3, -2, -1, -5, -3])


def test_ppo_gradient_matches_clipped_surrogate():
    x = np.array(
        [[1.0, 0], [1.0, 1.0], [1.0, -2.0], [1.0, 1.5], [1.0, -0.5], [1.0, 0.25]]
    )
    theta = np.array([0.02, 0.17])
    wait = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    prior = np.array([0.25, 0.6, 0.1, 0.75, 0.8, 0.9])
    advantage = np.array([2.0, -1.0, -1.0, 3.0, -2.0, 1.0])

    def surrogate(t):
        p = execution.probability(x, t)
        ratio = (wait * p + (1 - wait) * (1 - p)) / (
            wait * prior + (1 - wait) * (1 - prior)
        )
        return np.minimum(
            ratio * advantage, np.clip(ratio, 0.8, 1.2) * advantage
        ).mean()

    h = 1.0e-6
    expected = [
        (surrogate(theta + d * h) - surrogate(theta - d * h)) / (2 * h)
        for d in np.eye(2)
    ]
    gradient = execution.gradient(
        x, wait, prior, execution.probability(x, theta), advantage
    )
    np.testing.assert_allclose(gradient, expected, rtol=1e-6, atol=1e-9)
    assert np.any(np.abs(gradient) > 0)
    assert execution.divergence(prior, prior) == 0.0
    assert execution.divergence(prior, 1 - prior) > 0


def test_actor_learns_direction_kl_guard_and_no_random_state_leak(monkeypatch):
    x = np.zeros((512, 5, 7))
    x[:, :, 0] = 1
    prices = np.tile(40 - np.arange(6) / 10, (len(x), 1))
    later = execution.fit_timing(x, prices, 17)
    earlier = execution.fit_timing(x, prices[:, ::-1], 17)
    assert later.delays(x[0]) == (5, 5) and earlier.delays(x[0]) == (0, 0)
    assert 0 < later.actor.updates <= 48 and 0 <= later.actor.max_kl <= 0.02
    again = execution.fit_timing(x, prices, 17)
    np.testing.assert_array_equal(later.actor.theta, again.actor.theta)
    with pytest.raises(ValueError, match="episodes"):
        execution.fit_timing(x[:, :3], prices, 17)
    with patch.object(execution, "divergence", return_value=0.05):
        rejected = execution.fit_timing(x, prices, 17)
        assert rejected.actor.updates == 0 and not rejected.actor.theta.any()
    monkeypatch.setattr(execution, "gradient", lambda *a: np.full(7, np.nan))
    with pytest.raises(ValueError, match="PPO"):
        execution.fit_timing(x, prices, 17)


def test_whole_days_training_median_and_ablation_isolation(monkeypatch):
    days = np.repeat([0.0, 1.0, 2.0, 3.0], [19, 22, 24, 20])
    index = boost.day_draw(days, 19)
    for day in np.unique(days):
        original = np.flatnonzero(days == day)
        drawn = index[days[index] == day]
        assert len(drawn) % len(original) == 0
        assert list(drawn) == list(original) * (len(drawn) // len(original))
    x = np.column_stack([np.arange(len(days)), np.ones(len(days))])
    y = np.arange(len(days), dtype=float)
    transform = boost.robust(x)
    assert transform.median[0] == 42 and transform.width[1] == 1
    assert transform.apply(np.array([[1e6, 1.0]]))[0, 0] < 1.1
    draws = []

    def stub(backend, train, target, both, **kw):
        draws.append((tuple(train[:, 0]), kw["seed"]))
        return both[:, 0] / 2

    monkeypatch.setattr(boost, "_predict", stub)
    test = x[:5] + 2
    price = boost.predict("xgboost", x, y, days, test, None, 12)
    draws.clear()
    news = boost.predict(
        "xgboost",
        x,
        y,
        days,
        test,
        (np.ones((len(days), 3)), np.zeros((len(test), 3))),
        12,
    )
    assert draws[3:7] == draws[7:11] == draws[11:15]
    for k in price.test:
        np.testing.assert_array_equal(price.test[k], news.test[k])
    assert not np.array_equal(index, boost.day_draw(days, 20))
    with pytest.raises(ValueError, match="event"):
        boost.predict("xgboost", x, y, days, test, (x, x[:5]), 1)
    with pytest.raises(ValueError, match="settled"):
        boost.predict("xgboost", x, y[1:], days, test, None, 12)
    with pytest.raises(ValueError, match="forecast"):
        boost.predict("xgboost", x, y, days, test * np.nan, None, 12)


def test_xgboost_config_missing_backend_and_invalid_prediction(monkeypatch):
    args = {}

    def create(**options):
        args.update(options)
        return SimpleNamespace(fit=lambda *a: None, predict=lambda rows: np.nan)

    with patch.object(
        boost, "import_module", return_value=SimpleNamespace(XGBRegressor=create)
    ):
        x = np.ones((60, 4))
        y = np.arange(60)
        with pytest.raises(ValueError, match="tree"):
            boost._predict("xgboost", x, y, x, clean=False, forest=False, seed=5)
        assert args["n_jobs"] == 1 and args["max_depth"] == 2
        assert args["n_estimators"] == 48 and args["random_state"] == 5
    with patch.object(boost, "import_module", side_effect=ImportError):
        with pytest.raises(FoundryError, match="policy_backend"):
            boost._regressor("xgboost", 12, False)
        result = boost._predict(
            "xgboost", x, y * 0, x[:8], clean=True, forest=False, seed=2
        )
        assert list(result) == [0] * 8


def test_exact_settlement_cutoff_and_future_shock(tmp_path):
    path = make_fixture(tmp_path / "input", news=False, test_days=1)
    plan = read_plan(path)
    bars, events = inputs(path.parent, plan)
    g = grid(plan, bars, events)
    start = 8 * SLOTS
    # Force the preceding label to settle at (not before) the decision.
    times = list(g.times)
    times[start - 1] = times[start] - timedelta(minutes=31)
    from dataclasses import replace

    g = replace(g, times=tuple(times))

    def fake(backend, x, y, test, **kw):
        return test[:, 0] + np.mean(y)

    with patch.object(boost, "_predict", side_effect=fake):
        a = engine.fit(g, start, plan)
        after = bars.copy()
        after[-1, :, 20:, :4] *= 1.8
        shifted = replace(grid(plan, after, events), times=g.times)
        b = engine.fit(shifted, start, plan)
        assert a.receipt == b.receipt and a.receipt.examples == (start - 1) * 5
        for name in a.predictions.test:
            np.testing.assert_array_equal(
                a.predictions.test[name][0], b.predictions.test[name][0]
            )
        np.testing.assert_array_equal(a.timing.actor.theta, b.timing.actor.theta)
        with pytest.raises(ValueError, match="coverage"):
            engine.fit(g, 1, plan)


def test_price_weighted_selection_and_observable_forecast_scores():
    s = np.array([60.0, HURDLE, 40.0, np.nan])
    prior = np.array([5.0, 12.0, 60.0, 15.0])
    assert engine.select(s, prior) == 2
    assert engine.select(s, prior, momentum=True) == 0
    assert engine.select(np.full(4, HURDLE), prior) is None
    acc = engine.Accuracy(examples=4)
    with pytest.raises(ValueError, match="realized"):
        acc.summary("bag")
    acc.score(s, np.array([30.0, 10.0, 20.0, 300.0]))
    acc.score(np.ones(4), np.ones(4))
    result = acc.summary("bag")
    assert result.ranked_slots == 1 and result.rank_correlation == pytest.approx(1)
    assert result.rows == 7 and result.mae == pytest.approx((40 + HURDLE) / 7)
