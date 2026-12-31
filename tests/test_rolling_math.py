"""Check the algebra against independent numerical and accounting identities."""

import statistics
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.market_time import MINUTE
from signal_foundry.trading.models import Limits
from signal_foundry.trading.rehearsal import ExecutionBook
from signal_foundry.trading.rolling import learners, policy
from signal_foundry.trading.rolling.contracts import EnsemblePoint, RollingWork
from signal_foundry.trading.rolling.engine import compare
from signal_foundry.trading.rolling.ensemble import evaluate
from signal_foundry.trading.rolling.grid import aligned, folds, relationship
from signal_foundry.trading.rolling.ledger import Account, market
from signal_foundry.trading.session_returns import dates
from tests.minute_helpers import inputs
from tests.rolling_helpers import panel

FEE = Decimal(".001")
values = st.integers(-5000, 5000)


@settings(max_examples=45, deadline=None)
@given(st.lists(st.tuples(values, values, values), min_size=2, max_size=120))
def test_covariance_and_projection(rows):
    X = np.asarray(rows, dtype=float)
    r = relationship(X)
    for i in range(3):
        for j in range(3):
            a, b = X[:, i].tolist(), X[:, j].tolist()
            expected = statistics.covariance(a, b)
            assert r.covariance[i, j] == pytest.approx(expected, abs=1e-8)
            correlation = (
                statistics.correlation(a, b)
                if len(set(a)) > 1 and len(set(b)) > 1
                else 0
            )
            assert r.correlation[i, j] == pytest.approx(correlation)
    # Check the shrunk normal equations without reusing the learner's solve.
    s = np.cov(X, rowvar=False)
    normal = (0.9 * s + 0.1 * np.diag(np.diag(s)))[1:, 1:] + 1e-8 * np.eye(2)
    np.testing.assert_allclose(normal @ r.weights, 0.9 * s[1:, 0], atol=1e-7)
    assert r.move == pytest.approx(
        sum(a * b for a, b in zip(X[-1, 1:], r.weights, strict=True))
    )


@pytest.mark.parametrize(
    "rows",
    [
        np.ones(2),
        np.ones((2, 4)),
        np.ones((1, 3)),
        np.ones((121, 3)),
        np.array([[0, 0, 1], [1, 2, np.nan]]),
    ],
)
def test_bad_relationship_shape_and_values(rows):
    with pytest.raises(FoundryError, match="peer_window"):
        relationship(rows)


def test_zero_variance_collinear_and_fold_only_transform():
    m = np.arange(-4.0, 5.0)
    rel = relationship(np.stack([m, -2 * m, np.zeros_like(m)], axis=1))
    assert rel.correlation[0, 1] == pytest.approx(-1)
    assert rel.correlation[0, 2] == 0 and rel.weights[1] == 0
    assert rel.weights[0] == pytest.approx(-0.45)
    rel = relationship(np.stack([m, m, m], axis=1))
    np.testing.assert_allclose(rel.weights, [9 / 19, 9 / 19])
    scaled = learners.scale(np.array([[4.0, 1.0], [6.0, 1.0], [1000.0, 5.0]]), 2)
    np.testing.assert_allclose(scaled, [[-1.0, 0.0], [1.0, 0.0], [995.0, 4.0]])


def test_clock_and_identity_rejections(tmp_path):
    path, plan = panel(tmp_path, gap=True)
    with pytest.raises(FoundryError, match="peer_gap"):
        aligned(plan, tmp_path, "AAA")
    work = RollingWork.model_validate(
        dict(
            state=str(tmp_path),
            config=str(path),
            config_identity="0" * 64,
            selection=dict(symbol="AAA", artifact="1" * 64),
        )
    )
    with pytest.raises(FoundryError, match="rolling_plan"):
        compare(tmp_path, work)
    with pytest.raises(FoundryError, match="rolling_profile"):
        aligned(plan, tmp_path, "XXX")
    _, tiny = inputs(tmp_path)
    with pytest.raises(FoundryError, match="rolling_profile"):
        aligned(tiny, tmp_path, "AAA")
    tiny = tiny.model_copy(update={"window": 20})
    rows = aligned(tiny, tmp_path, "AAA")
    with pytest.raises(FoundryError, match="rolling_short"):
        list(folds(tiny, rows, 30))
    with pytest.raises(FoundryError, match="rolling_history"):
        list(folds(tiny, rows))
    with pytest.raises(ValueError, match="Unsupported"):
        list(folds(tiny, rows, 6))


def test_early_close_no_overnight_and_lagged_labels(tmp_path):
    _, plan = panel(tmp_path)
    bars = aligned(plan, tmp_path, "BBB")
    assert list(bars) == ["BBB", "AAA", "CCC"]
    dates = plan.sessions
    for period in (5, 30):
        batches = list(folds(plan, bars, period))
        for batch in batches:
            at = batch.test[0].features.at
            assert all(r.exit_at < at for r in batch.training)
            assert all(r.exit_at == r.features.at + period * MINUTE for r in batch.test)
            assert all(r.features.relation.count == 120 for r in batch.test)
        assert batches[1].test[0].features.at == dates[4].opening + 141 * MINUTE
        assert batches[-1].test[-1].exit_at <= dates[-1].closing - 10 * MINUTE
    f = next(folds(plan, bars))
    x = f.test[0].features
    assert x.at == dates[4].opening + 21 * MINUTE
    prev = np.array(
        [[float(b.close) for b in name[: 4 * 210 + 20]] for name in bars.values()]
    )
    before = []
    for start in range(0, 4 * 210 + 1, 210):
        v = prev[:, start + 4 : start + 210 : 5]
        before.extend((10000 * (v[:, 1:] / v[:, :-1] - 1)).T)
    np.testing.assert_allclose(
        x.relation.covariance, np.cov(before[-120:], rowvar=False)
    )
    assert x.reference == float(bars["BBB"][4 * 210 + 19].close)
    assert x.row(True)[:9] == x.row(False)


def test_q_rewards_switch_costs_and_ties(tmp_path):
    _, plan = panel(tmp_path)
    row = next(folds(plan, aligned(plan, tmp_path, "AAA"))).training[-1]
    for reward in (-22.0, 0.0, 16.0, 21.0):
        learned = policy.learn([replace(row, target=reward)], False, 10)
        sid = policy.state(row.features, False)
        assert learned.last_delta == 0
        for held in (0, 1):
            close = -10 * held
            buy = reward - 10 * (1 - held) - 10 * (1 + reward / 10000)
            np.testing.assert_allclose(
                learned.values[sid, held], [[close, buy], [close, buy]]
            )
            assert learned.long(row.features, bool(held), True) == (buy > close)
    rows = [replace(row, target=0)]
    tied = policy.learn(rows, True, 0)
    assert not tied.long(row.features, True, False)
    assert not tied.long(row.features, False, True)


def venue(directory):
    _, plan = panel(directory)
    days = plan.sessions[4:]
    bars = aligned(plan, directory, "AAA")["AAA"][-360:]
    prices = tuple(b.open for b in bars)
    times = {bar.at: i for i, bar in enumerate(bars)}
    tape = SimpleNamespace(
        quantity=1,
        times=tuple(times),
        prices=tuple(map(float, prices)),
        fee_bps=10,
        hurdle_bps=30.02,
        window=20,
        dates=dates(days, times, prices, Limits(), FEE, 20),
    )
    return market(tape, bars, 10)


def test_distinct_exit_rules_expiry_and_marking(tmp_path):
    m = venue(tmp_path)

    def point(at, est):
        return EnsemblePoint(
            opened=at, actual_bps=0.0, own=(est,) * 3, peers=(est,) * 3
        )

    points = [point(21, 40.0), point(26, 4.0), point(31, 3.0), point(36, -1.0)]
    first = evaluate(m, "own", "recheck", points).path
    other = evaluate(m, "peers", "band", points).path
    assert first.deals[0].closed == 26
    assert other.deals[0].closed == 36
    assert first.decisions == other.decisions == len(points)
    assert first.costs == pytest.approx(float((m.prices[21] + m.prices[26]) * FEE))
    assert first.values[21] == pytest.approx(-float(m.prices[21] * FEE))
    assert first.daily[0].exposed_minutes == 5 and other.daily[0].exposed_minutes == 15
    assert first.daily[1].net == 0
    expiry = evaluate(m, "own", "band", [point(t, 50) for t in range(21, 60, 5)]).path
    assert [(t.opened, t.closed) for t in expiry.deals] == [(21, 51), (56, 86)]
    assert not evaluate(m, "own", "band", [point(21, 30.02)]).path.deals
    with pytest.raises(FoundryError, match="rolling_clock"):
        market(m.tape, m.bars[1:], 10)


def test_fails_closed_on_risk_and_respects_entry_cap(tmp_path):
    m = venue(tmp_path)
    book = Account(ExecutionBook(Limits(maximum_order_notional="1"), FEE))
    book.step(m, 21, True)
    assert book.book.entry is None and book.book.size_blocks == 1
    book = Account(ExecutionBook(Limits(), FEE))
    book.step(m, 21, True)
    with pytest.raises(FoundryError, match="rolling_unclosed"):
        book.path(m)
    book = Account(ExecutionBook(Limits(maximum_session_loss="0.01"), FEE))
    with pytest.raises(FoundryError, match="rolling_halt"):
        book.step(m, 21, True)


def test_programmed_backends_failure_and_missing_optional(monkeypatch):
    monkeypatch.setattr(learners, "find_spec", lambda _: None)
    stub = SimpleNamespace(__version__="1.0")
    monkeypatch.setattr(learners, "import_module", lambda _: stub)
    assert learners.backends() == (("numpy 1.0", "sklearn 1.0"), ())
    with patch.object(learners, "import_module", side_effect=OSError):
        with pytest.raises(FoundryError, match="rolling_backend"):
            learners.backends()
    with pytest.raises(ValueError, match="Unknown"):
        learners._regressor("momentum")
    with pytest.raises(ValueError, match="Unknown"):
        learners._regressor("catboost")
    with patch.object(learners, "find_spec", return_value=object()) as lookup:
        assert learners.backends()[1] == ("xgboost",)
        lookup.assert_called_once_with("xgboost")
    with pytest.raises(FoundryError, match="rolling_forecast"):
        learners._check(np.ones(3), np.ones((5, 3)), np.ones(4))
