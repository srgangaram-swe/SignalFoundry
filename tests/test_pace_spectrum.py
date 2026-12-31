"""Independent Fourier arithmetic, time alignment and out-of-sample controls."""

from __future__ import annotations

import cmath
import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from signal_foundry.trading.pace import decisions, features, models, spectrum
from signal_foundry.trading.pace.schedule import VIEWS
from signal_foundry.trading.policy_lab import boost
from signal_foundry.trading.policy_lab.plan import HURDLE


def direct(x):
    """Use scalar trigonometry and a full two-sided sum as a reference."""
    n = len(x)
    center = math.fsum(x) / n
    weights = [(1 - math.cos(2 * math.pi * j / (n - 1))) / 2 for j in range(n)]
    y = [(v - center) * w for v, w in zip(x, weights, strict=True)]
    z = [
        sum(v * cmath.exp(-2j * math.pi * k * j / n) for j, v in enumerate(y))
        for k in range(n)
    ]
    total = math.fsum(t * t for t in y) - abs(z[0]) ** 2 / n
    energy = total / math.fsum(t * t for t in weights)
    shares = [0.0] * 4
    entropy = 0
    for k in range(1, n // 2 + 1):
        p = (abs(z[k]) ** 2 + (0 if k * 2 == n else abs(z[-k]) ** 2)) / (n * total)
        shares[sum(k / n >= limit for limit in (1 / 16, 1 / 8, 1 / 4))] += p
        if p > 0:
            entropy -= p * math.log(p)
    return z[: n // 2 + 1], [*shares, entropy / math.log(n // 2), math.log1p(energy)]


@pytest.mark.parametrize("n", [16, 32, 64])
def test_independent_transform_nyquist_phase_and_power(n):
    t = np.arange(n)
    wave = np.cos(2 * np.pi * t / 8 + 0.54)
    x = np.stack([wave, (-1.0) ** t, np.random.default_rng(71).normal(size=n)])
    z = spectrum.transform(x)
    summary = spectrum.summary(x)
    for i, v in enumerate(x):
        coefficients, result = direct(v)
        np.testing.assert_allclose(z[i], coefficients, atol=2e-12)
        np.testing.assert_allclose(summary[i], result, atol=2e-12)
    assert np.argmax(abs(z[0])) == n // 8 and np.argmax(abs(z[1])) == n // 2
    np.testing.assert_allclose(summary[:, :4].sum(axis=1), 1)
    np.testing.assert_allclose(
        spectrum.summary(5 * x + 27)[:, :5], summary[:, :5], atol=1e-13
    )
    np.testing.assert_array_equal(spectrum.summary(np.full_like(x, 1.1)), 0)
    if n == 64:
        np.testing.assert_array_equal(spectrum.phase(np.ones_like(x)), 0)
        np.testing.assert_allclose(spectrum.phase(-x), -spectrum.phase(x), atol=1e-14)
        assert spectrum.phase(x)[0, 1] == pytest.approx(
            math.cos(0.54) * 0.81, abs=0.015
        )
        assert spectrum.phase(x)[0, 5] > 0
        np.testing.assert_allclose(
            spectrum.phase(x * 7 + 100), spectrum.phase(x), atol=1e-12
        )


def test_alignment_invalid_input_and_disjoint_tail():
    a = np.random.default_rng(17).normal(size=(3, 64))
    for bad in (a[:0], a[:, :1], a[0], np.full_like(a, np.nan)):
        with pytest.raises(ValueError):
            spectrum.transform(bad)
    with pytest.raises(ValueError):
        spectrum.phase(a[:, :32])
    before = spectrum.describe(a)
    a[:, :32] *= 5
    after = spectrum.describe(a)
    np.testing.assert_array_equal(before.narrow, after.narrow)
    np.testing.assert_array_equal(before.medium, after.medium)
    assert not np.array_equal(before.wide, after.wide)
    np.testing.assert_allclose(after.delta, after.medium - spectrum.summary(a[:, :32]))


def bars():
    t = np.arange(390)
    price = np.array([20 + 5 * j + 0.18 * np.sin((j + 1) * t / 7.0) for j in range(3)])
    return np.stack(
        (price, price + 0.02, price - 0.02, price, np.ones_like(price) * 100), axis=2
    )


def test_no_future_bar_in_history_even_in_the_same_session():
    x = bars()
    rows = features.observe(x)
    assert len(rows) == 900 and rows.minute[0] == 65 and rows.minute[-1] == 364
    targets = features.labels(x, rows)
    np.testing.assert_allclose(targets[0], 1e4 * (x[0, [71, 81], 0] / x[0, 66, 0] - 1))
    x[:, 81:, :4] *= 1.1
    revised = features.observe(x)
    assert targets[0, 1] != features.labels(x, revised)[0, 1]
    cut = rows.minute <= 81
    for view in VIEWS:
        a = models.matrix(rows, view)
        b = models.matrix(revised, view)
        np.testing.assert_array_equal(a[cut], b[cut])
        assert not np.array_equal(a[~cut], b[~cut])
    x[:, 81] = np.nan
    missing = features.observe(x)
    np.testing.assert_array_equal(np.unique(missing.minute), np.r_[65:82, 147:365])
    assert np.isnan(features.labels(x, missing)[0, 1])
    x[1:, 0:65, 3] = 95
    assert features.observe(x).stock[0] == 0
    for offset in range(5):
        assert len(features.observe(bars(), offset=offset)) == 180


def test_bad_prices_offsets_dimensions():
    x = bars()
    for bad, k in [
        (x[:, 1:], 0),
        (x[:0], 1),
        (x, 5),
        (x, -1),
        (x * 0, None),
        (x * 100, None),
    ]:
        with pytest.raises(ValueError):
            features.observe(bad, offset=k)


def test_rolling_samples_and_identical_bootstrap_draws(monkeypatch):
    x = bars()
    start = date(2025, 3, 1)
    days = [(start + timedelta(days=i)).isoformat() for i in range(21)]
    prior = [models.historical(d, x) for d in days[:-1]]
    assert len({r.rows.minute[0] for r in prior}) == 5
    rows = features.observe(x)
    records = []

    def fit(backend, train, targets, test, **params):
        assert train.shape[0] == len(targets) == 7200 and len(test) == 9000
        assert params["clean"] and not params["forest"]
        records.append(
            (
                params["seed"],
                train[:, : rows.time.shape[1]].tobytes(),
                targets.tobytes(),
            )
        )
        return np.zeros(len(test))

    monkeypatch.setattr(boost, "_predict", fit)

    def train(samples):
        return tuple(models.fit("histogram", samples, days[-1], rows))

    fits = train(prior)
    assert tuple(f.view for f in fits) == VIEWS
    assert len(records) == 28 and len(set(records)) == 4
    assert all(records[i] == records[i % 4] for i in range(len(records)))
    score = models.score(rows, features.labels(x, rows), fits)
    assert all(s.examples == 3600 and s.observations == 900 for s in score)
    assert all(s.test == s.zero and s.ranked == 0 and s.rank is None for s in score)
    actual = features.labels(x, rows)
    aligned = models.score(rows, actual, (replace(fits[0], forecasts=-actual),))
    assert all(s.ranked == 300 and s.rank == pytest.approx(-1) for s in aligned)
    with pytest.raises(ValueError, match="endpoints"):
        models.score(rows, np.full_like(actual, np.nan), fits)
    broken = [
        replace(sample, targets=np.full_like(sample.targets, np.nan))
        for sample in prior
    ]
    for sample in [
        broken,
        prior[:19],
        prior[::-1],
        [prior[0]] * 20,
        [*prior[:-1], models.historical(days[-1], x)],
    ]:
        with pytest.raises(ValueError):
            train(sample)


def test_candidates_use_the_price_hurdle_and_a_deterministic_clock():
    rows = features.observe(bars())
    rows.drop[:] = -1
    rows.bounce[:] = False
    rows.drop[1] = -55
    rows.bounce[1] = True
    scores = np.full((len(rows), 2), HURDLE)
    scores[0, 1] = HURDLE + 1
    scores[1] = HURDLE + 2
    scores[2] = HURDLE + 2
    scores[4, 1] = HURDLE + 3
    f = tuple(models.Model(view, scores, (0.0, 0.0), (100, 100)) for view in VIEWS)
    plans = decisions.opportunities(rows, f, ("AAA", "BBB", "CCC"))
    assert len(plans["slow"]) == 8 and len(plans["fast"]) == 300
    assert len(plans["bounce"]) == len(plans["screened"]) == 1
    assert plans["bounce"][0].symbol == plans["screened"][0].symbol == "BBB"
    assert [(v.symbol, v.hold) for v in plans["phase"]] == [("CCC", 5), ("BBB", 15)]
    assert len(plans["rank_time"]) == 8 and plans["rank_phase"][1].symbol == "AAA"
    assert len(plans["coarse"]) == 1
    assert not plans["cash"]
