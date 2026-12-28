"""Causality and differential checks with two independent numerical references."""

from datetime import timedelta
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.forecast import (
    Sample,
    feature,
    fit,
    hurdle,
    on_schedule,
    study_symbol,
    windows,
)
from signal_foundry.trading.market_time import MINUTE
from tests.minute_helpers import SESSIONS, bars, inputs

START = SESSIONS[0].opening


@given(
    st.lists(
        st.tuples(st.integers(-500, 500), st.integers(-100, 100)),
        min_size=1,
        max_size=70,
    )
)
@settings(max_examples=50, deadline=None)
def test_ridge_matches_augmented_least_squares(observations):
    """Solve the augmented design by SVD, independent of the closed form."""
    rows = [
        Sample(START + i * MINUTE, float(x), Decimal(100), Decimal(100 + y / 100))
        for i, (x, y) in enumerate(observations)
    ]
    fitted = fit("AAA", rows)
    x = np.array([r.x for r in rows])
    y = np.array([r.y for r in rows])
    z = (x - x.mean()) / (x.std() or 1)
    design = np.column_stack([np.ones_like(z), z])
    penalty = np.array([[0, np.sqrt(len(rows) * 0.1)]])
    beta = np.linalg.lstsq(np.vstack([design, penalty]), np.r_[y, 0], rcond=None)[0]
    np.testing.assert_allclose(
        [fitted.predict(r.x) for r in rows], design @ beta, atol=1e-9, rtol=1e-12
    )


def test_time_grid_lag_costs_and_reversal(tmp_path):
    _, plan = inputs(tmp_path)
    history = bars()
    times = {b.at: b for b in history}
    day = windows(SESSIONS[0], times, plan.window)
    assert [int((sample.at - START) / MINUTE) for sample in day.samples] == [
        3,
        9,
        15,
        21,
        27,
    ]
    first = day.samples[0]
    assert first.x == pytest.approx((122 / 121 - 1) * 10000)
    assert (first.entry, first.exit) == (124, 129)
    assert first.y == pytest.approx(50000 / 124)
    assert not on_schedule(
        START, START + 45 * MINUTE, first.at + timedelta(seconds=1), 3
    )
    assert hurdle(plan) == pytest.approx((1.001 / 0.999 - 1) * 10000 + 10)
    result = study_symbol("AAA", "a" * 64, history, SESSIONS, plan)
    scores = result.score
    assert scores.training.count == 20
    assert scores.validation.count == 5
    assert scores.holdout.count == 10 and scores.trades == 5
    assert scores.gross == 25
    assert scores.turnover == 1385
    assert scores.net == pytest.approx(25 - 1.385)
    assert scores.always_enter_net == pytest.approx(-2.40)
    assert scores.best_day > 0 and scores.worst_day == scores.drawdown == 0
    assert scores.recent == result.daily
    assert scores.missing_test == scores.missing_training == 0


def test_bad_fills_generate_losses_and_drawdown_with_identical_signal(tmp_path):
    _, plan = inputs(tmp_path)
    history = list(bars(reverse=False))
    # Only the last session's exit opens fall. The close feature stays unchanged.
    for minute in (9, 15, 21, 27, 33):
        row = history[minute - 45]
        price = row.open - 10
        history[minute - 45] = type(row).model_validate(
            {**row.wire(), "open": price, "low": price}
        )
    scores = study_symbol("AAA", "a" * 64, tuple(history), SESSIONS, plan).score
    assert scores.trades == 10
    assert scores.turnover == 1385 + 1335
    assert scores.gross == 0 and scores.net == pytest.approx(-2.72)
    assert scores.net_double_cost == pytest.approx(-5.44)
    assert scores.net_triple_cost == pytest.approx(-8.16)
    assert scores.worst_day == scores.drawdown == pytest.approx(-26.335)


def test_future_mutations_leave_features_validation_and_fitted_model_unchanged(
    tmp_path,
):
    _, plan = inputs(tmp_path)
    normal = bars(reverse=False)
    changed = bars()
    a = study_symbol("AAA", "a" * 64, normal, SESSIONS, plan)
    b = study_symbol("AAA", "b" * 64, changed, SESSIONS, plan)
    assert a.model == b.model
    assert a.score.training == b.score.training
    assert a.score.validation == b.score.validation
    assert a.score.holdout != b.score.holdout
    assert a.daily[0] == b.daily[0] and a.daily[-1] != b.daily[-1]
    # Alter the bar after the last available close and before simulated entry.
    edited = {r.at: r for r in normal}
    old = windows(SESSIONS[0], edited, 3)
    edited[START + 3 * MINUTE] = edited[START + 3 * MINUTE].model_copy(
        update={"close": Decimal(124)}
    )
    assert windows(SESSIONS[0], edited, 3).samples[0] == old.samples[0]


def test_constant_input_stays_in_cash_and_unpriced_windows_remain_visible(tmp_path):
    _, plan = inputs(tmp_path)
    flat = tuple(
        row.model_copy(
            update=dict.fromkeys(("open", "close", "low", "high"), Decimal(100))
        )
        for row in bars()
    )
    # An opening gap in training and an untraded exit in testing.
    stop = next(
        i for i, b in enumerate(flat) if b.at == SESSIONS[-1].opening + 9 * MINUTE
    )
    damaged = list(flat)
    damaged[stop] = damaged[stop].model_copy(update={"volume": Decimal(0)})
    result = study_symbol("AAA", "a" * 64, tuple(damaged[1:]), SESSIONS, plan)
    assert result.score.missing_training == 1
    assert result.score.missing_test == 2
    assert result.score.holdout.count == 8
    assert result.score.trades == result.score.net == 0
    assert result.score.always_enter_net == pytest.approx(-1.6)
    assert result.model.slope == 0 and result.model.scale == 1


def test_refuse_empty_or_invalid_inputs(tmp_path):
    _, plan = inputs(tmp_path)
    data = bars()
    with pytest.raises(FoundryError, match="feature_window"):
        feature(data[:1])
    with pytest.raises(FoundryError, match="study_sample"):
        fit("AAA", [])
    with pytest.raises(FoundryError, match="forecast_range"):
        fit("AAA", [Sample(START, 1.0, Decimal(1), Decimal(2))]).predict(float("inf"))
    with pytest.raises(FoundryError, match="study_coverage"):
        windows(SESSIONS[0], {}, 3)
    for symbol, rows, reason in [
        ("ZZZ", data, "study_sample"),
        ("AAA", (), "study_sample"),
        ("AAA", data * 100, "study_sample"),
        ("AAA", data[::-1], "study_order"),
        ("AAA", (data[0], *data), "study_order"),
        (
            "AAA",
            (data[0].model_copy(update={"at": START + timedelta(seconds=1)}),),
            "study_order",
        ),
    ]:
        with pytest.raises(FoundryError, match=reason):
            study_symbol(symbol, "a" * 64, rows, SESSIONS, plan)
    for count in (3, 4):
        with pytest.raises(FoundryError, match="study_split"):
            study_symbol("AAA", "a" * 64, data, SESSIONS[:count], plan)
