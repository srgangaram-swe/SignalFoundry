"""Reference graph, past-only features and adverse execution paths."""

from decimal import Decimal
from itertools import combinations

import numpy as np
import pytest
from pydantic import ValidationError

from foundry_build.policy_fixture import make_fixture
from signal_foundry.trading.policy_lab.opening import (
    Candidate,
    _Account,
    breakout,
    evaluate_openings,
    observed_best,
    sale,
    screen,
)
from signal_foundry.trading.policy_lab.opening_contract import (
    ENTRY,
    EXIT,
    METHODS,
    OpeningOrder,
    audit_opening,
)
from signal_foundry.trading.policy_lab.opening_model import (
    Conditions,
    laplacian,
    morning,
    sample,
    smooth,
    train,
)
from signal_foundry.trading.policy_lab.panel import inputs
from signal_foundry.trading.policy_lab.plan import Plan, read_plan


def bars():
    data = np.full((21, 4, 390, 5), 20.0)
    data[:, :, :, 4] = 4000
    data[:, :, :, 1] = 20.4
    data[:, :, :, 2] = 19.6
    data[-1, :, :5, 3] = 20.2
    return data


def test_conditional_mean_matches_explicit_regularized_least_squares():
    rng = np.random.default_rng(101)
    z = rng.integers(0, 8, size=100, dtype=np.int64)
    r = rng.normal(size=100)
    r[0] = 10000
    learned = smooth(z, r)
    basis = np.eye(9)
    edges = np.array(
        [
            basis[i] - basis[j]
            for i, j in combinations(range(9), 2)
            if (j - i == 1 and i // 3 == j // 3) or j - i == 3
        ]
    )
    assert np.array_equal(edges.T @ edges, laplacian())
    y = np.clip(r, *np.percentile(r, [1, 99]))
    a = np.vstack([basis[z], np.sqrt(12) * edges, np.sqrt(12) * basis])
    b = np.concatenate((y, np.zeros(12), np.full(9, y.mean() * np.sqrt(12))))
    expected = np.linalg.lstsq(a, b, rcond=None)[0]
    np.testing.assert_allclose(learned.conditional, expected, atol=1e-10)
    assert learned.common == pytest.approx(y.mean())
    assert learned.errors((z, r)).graph > 90
    np.testing.assert_allclose(smooth(z, np.ones(100)).conditional, 1.0)
    for x, y in [(z[:29], r[:29]), (z[:30], r), (z + 9, r), (z, r * np.nan)]:
        with pytest.raises(ValueError):
            smooth(x, y)
    with pytest.raises(ValueError, match="No observed"):
        learned.errors((z[:0], r[:0]))


def test_graph_training_rejects_bad_solve(monkeypatch):
    monkeypatch.setattr(np.linalg, "solve", lambda a, b: np.zeros(9))
    with pytest.raises(ValueError, match="Unstable"):
        smooth(np.zeros(30, dtype=np.int64), np.ones(30))


def test_opening_state_ignores_later_outcomes_and_prices():
    data = bars()
    day = data[-1]
    day[0, :5, 3] = 19.9
    day[1, :5, 3] = 20.0
    day[2, :5, 3] = 20.1
    day[3, 4, 3] = 91.0
    state = morning(day[:, :5])
    assert state.cells.tolist() == [3, 4, 5]
    model = Conditions(31.0, np.arange(9) * 8.0)
    assert model.choice(state, stratified=True) == 2
    assert model.choice(state, stratified=False) == 2
    day[2, EXIT] = np.nan
    assert sample(state, day)[0].tolist() == [3, 4]
    assert model.choice(morning(day[:, :5]), stratified=True) == 2
    assert train(data[:-1])[1].rows == 80
    with pytest.raises(ValueError, match="prior"):
        train(data)
    with pytest.raises(ValueError, match="opening five"):
        morning(day)
    with pytest.raises(ValueError, match="cross-section"):
        morning(day[:2, :5])


def test_relative_volume_denominator_and_range_use_prior_days_only():
    data = bars()
    prior, current = data[:-1], data[-1, :, :5]
    current[1, :, 4] *= 4
    current[2, 0] = np.nan
    prior[-1, 3, 8:19] = np.nan
    first, second = screen(prior, current)
    assert first.index == 0 and first.relative == 1.0
    assert (
        second.index == 1
        and second.relative == 4.0
        and second.atr == pytest.approx(0.8)
    )
    prior[-14:, 0, :, 4] = 1
    prior[-14:, 1, :, 1:3] = 20
    assert not screen(prior, current)
    with pytest.raises(ValueError):
        screen(prior[:14], current)
    prior = bars()[:-1]
    quiet = current.copy()
    quiet[:, 0, 0] = 21.0
    assert not screen(prior, quiet)


def test_unattainable_single_trip_best_matches_brute_force():
    rng = np.random.default_rng(20)
    d = np.full((4, 390), np.nan)
    d[:, 5:28] = rng.uniform(3, 115, size=(4, 23))
    d[:, 26] = 125
    expected = max(
        [Decimal(0)]
        + [
            Decimal(str(y)) * Decimal(".999") - Decimal(str(x)) * Decimal("1.001")
            for row in d[:, 5:28]
            for x, y in combinations(row, 2)
            if x <= 100 and y <= 100
        ]
    )
    assert observed_best(d) == float(expected)
    assert observed_best(np.tile(np.arange(390, 0, -1), (3, 1))) == 0
    with pytest.raises(ValueError):
        observed_best(d[:, :10])


def test_confirmations_and_stops_wait_one_complete_minute():
    day = bars()[-1, 0]
    choice = Candidate(0, 21, 1, 1.5)
    assert breakout(day, choice) is None
    a = _Account("volume")
    assert a.execute("AAA", day, choice).outcome == "no_break"
    day[5, 3] = 21.2
    day[6, 0] = 2.0
    day[7, 2] = 19.7
    day[8, 0] = 99.0
    day[9, 0] = 18.0
    day[10:] = np.nan
    t = a.execute("AAA", day, choice)
    assert t.trade.entry == 7 and t.trade.exit == 9 and t.trade.stopped
    assert t.trade.buy == 20.0 and t.trade.sell == 18.0
    assert t.net == pytest.approx(-2.038)
    day[5] = np.nan
    assert a.execute("AAA", day, choice).outcome == "gap"
    day = bars()[-1, 0]
    day[EXIT - 1, 2] = 15
    assert sale(day, 7, 18) == (EXIT, True)
    assert sale(day, 7, None) == (EXIT, False)
    day[5, 3] = 21.2
    assert a.execute("AAA", day, Candidate(0, 21, 60, 1.5)).trade.exit == EXIT


def test_limits_missing_marks_and_reset():
    day = bars()[-1]
    for pos, value, problem in [
        (ENTRY, 101, "entry_limit"),
        (EXIT, 102, "exit_limit"),
        (EXIT, np.nan, "gap"),
        (ENTRY + 1, np.nan, "gap"),
        (ENTRY, 80, "loss_limit"),
    ]:
        path = day.copy()
        path[0, pos, 0] = value
        a = _Account("early_hold")
        broken = a.decide(("AAA",), path, 0, None)
        assert broken.outcome == problem and broken.net is None
        assert a.decide(("AAA",), day, 0, None).outcome == "not_run"
    a = _Account("early_hold")
    for i in range(2):
        day[0, EXIT, 0] = 7
        actual = a.decide(("AAA",), day, 0, None)
        assert actual.outcome == ("closed" if i == 0 else "loss_limit")
    assert _Account("graph").decide(("AAA",), day, None, None).outcome == "idle"


def test_malformed_report_and_future_day_perturbations(tmp_path):
    path = make_fixture(tmp_path / "a", opening=True)
    plan = read_plan(path)
    data, _ = inputs(path.parent, plan)
    a, b = evaluate_openings(plan, data)
    audit_opening((a, b), plan.symbols)
    assert tuple(o.method for o in a.orders) == METHODS
    changed = data.copy()
    changed[-1, :, 6:, :4] *= 1.01
    c, d = evaluate_openings(plan, changed)
    assert a == c and b.train == d.train
    assert [o.method for o in b.orders] == [o.method for o in d.orders]
    with pytest.raises(ValueError, match="dimensions"):
        evaluate_openings(plan, changed[1:])
    with pytest.raises(ValidationError):
        Plan.model_validate({**plan.wire(), "test_days": 1})

    def invalid(day):
        with pytest.raises(ValueError):
            audit_opening((day,), plan.symbols)

    invalid(a.model_copy(update={"orders": a.orders[::-1]}))
    invalid(
        a.model_copy(update={"observed": 0, "orders": tuple(a.orders)}).model_copy(
            update={"train": a.train.model_copy(update={"rows": 29})}
        )
    )
    original = a.orders[0]
    for changed_trade in [
        dict(buy=210),
        dict(entry=7),
        dict(stopped=True),
        dict(low=88),
        dict(sell=100.1),
    ]:
        with pytest.raises(ValidationError):
            OpeningOrder.model_validate(
                {**original.wire(), "trade": {**original.trade.wire(), **changed_trade}}
            )
    for update in [
        dict(net=999),
        dict(trade=None),
        dict(net=None),
        dict(outcome="idle", trade=None, net=0),
    ]:
        with pytest.raises(ValidationError):
            OpeningOrder.model_validate({**original.wire(), **update})
    for change in [{"symbol": "ZZZ"}, {"symbol": plan.symbols[2]}]:
        t = original.trade.model_copy(update=change)
        invalid(
            a.model_copy(
                update={
                    "orders": (original.model_copy(update={"trade": t}), *a.orders[1:])
                }
            )
        )
    altered = OpeningOrder(method="early_hold", outcome="not_run", trade=None, net=None)
    invalid(a.model_copy(update={"orders": (altered, *a.orders[1:])}))
    with pytest.raises(ValidationError):
        OpeningOrder(method="common", outcome="no_break", trade=None, net=0)
    volume = next(o for o in a.orders if o.method == "volume")
    assert volume.trade is not None
    with pytest.raises(ValidationError):
        OpeningOrder.model_validate(
            {**volume.wire(), "trade": {**volume.trade.wire(), "relative": 0.9}}
        )
