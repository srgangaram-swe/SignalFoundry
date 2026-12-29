"""Correctness checks for the untradeable bound and paired inference."""

from decimal import Decimal
from statistics import mean

import numpy as np
import pytest
from pydantic import ValidationError

from foundry_build.policy_bound import _summary, measure
from foundry_build.policy_distribution import render
from foundry_build.policy_fixture import make_fixture
from foundry_build.policy_reference import (
    checked,
    contrast,
    paired,
    strategy,
    summarize,
)
from signal_foundry.trading.policy_lab import engine
from signal_foundry.trading.policy_lab.contracts import Toolchain
from signal_foundry.trading.policy_lab.feasibility import ceiling
from signal_foundry.trading.policy_lab.ledger import Book
from signal_foundry.trading.policy_lab.panel import inputs
from signal_foundry.trading.policy_lab.plan import read_plan

WORKER = Toolchain(
    package="b" * 64, python="3.13", numpy="2.0", sklearn="1", xgboost=None
)


def test_impossible_best_trade_ignores_overpriced_tickets_and_keeps_unknowns():
    day = np.full((4, 390), 12.0)
    day[0, 21] = 11.0
    day[0, 22] = 8.0
    day[1, 51] = 15.0
    day[2, 51] = 101.0
    day[3, 61] = 16.0
    assert ceiling(day, last_delay=0) == Decimal("2.973")
    assert ceiling(day, last_delay=5) == Decimal("3.980")
    day[1, 24] = np.nan
    assert ceiling(day, last_delay=5) is None
    assert ceiling(day, last_delay=0) == Decimal("2.973")
    day[0, 51] = 0.0
    with pytest.raises(ValueError):
        ceiling(day, last_delay=0)
    with pytest.raises(ValueError):
        ceiling(day[:, :20], last_delay=5)
    assert _summary([None])["max_usd"] is None


def test_exact_sign_flips_multiplicity_and_resampling():
    assert paired([1.0] * 5).lower is None
    exact = paired([0.125] * 8)
    assert exact.adjusted_p == 4 * 2 / (2**8)
    assert exact.lower == exact.upper == 0.125
    assert paired([0.0] * 8).adjusted_p == 1
    values = [1.0, -1.0] * 10
    assert paired(values) == paired(tuple(values))
    assert paired(values).adjusted_p == 1.0
    for broken in ([], [np.nan], list(range(65))):
        with pytest.raises(ValueError):
            paired(broken)


def test_summaries_are_priced_by_day_and_validate_the_study(tmp_path):
    first = make_fixture(tmp_path / "demo", news=False)
    other = make_fixture(tmp_path / "other", news=False, backend="xgboost")
    bound = measure([first])
    assert bound["with_wait"]["known"] == 2
    assert bound["immediate"]["mean_usd"] <= bound["with_wait"]["mean_usd"]
    with pytest.raises(ValueError, match="Duplicate"):
        measure([first, first])
    with pytest.raises(ValueError):
        measure([])
    p = read_plan(other)
    other.write_text(p.model_copy(update={"source": "historical"}).model_dump_json())
    with pytest.raises(ValueError, match="Incompatible"):
        measure([first, other])
    plan = read_plan(first)
    bars, _ = inputs(first.parent, plan)
    # Flat prices avoid optional learners in this parent-process test.
    bars[:] = 10.0
    report = engine.evaluate("a" * 64, plan, bars, (), WORKER)
    assert report.events is None and report.scored is None
    assert report.hindsight == (0.0, 0.0)
    assert report.zero_mae == 0
    path = tmp_path / "ceilings.png"
    render([report], path)
    assert path.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(FileExistsError):
        render([report], path)
    with pytest.raises(ValueError, match="Mixed"):
        render([report, report], tmp_path / "bad.png")
    assert not (tmp_path / "bad.png").exists()
    stats = summarize([report])
    assert stats["days"] == 2 and stats["symbols"] == 5
    assert stats["errors"]["models"][0]["rank"] is None
    wait = next(r for r in stats["strategies"] if r["method"] == "q_timing")
    assert wait["trips"] == 18 and wait["saving"] == 0
    assert wait["held_percent"] == pytest.approx(100 * 270 / 390)
    assert wait["turnover"] == pytest.approx(9 * 20 / 500)
    assert wait["daily_std"] == 0
    assert wait["worst_five_percent"] == pytest.approx(-0.18)
    assert wait["net"] == wait["daily_drawdown"] == pytest.approx(-0.36)
    assert contrast([report], "immediate", "cash").difference == pytest.approx(-0.18)
    with pytest.raises(ValueError, match="Missing contrast"):
        contrast([report], "tone", "counts")
    with pytest.raises(ValueError, match="Mixed"):
        checked([report, report])
    with pytest.raises(ValueError):
        checked([])
    for wrong in [[None, 0.0], [1.0], [-0.1, 0.0]]:
        with pytest.raises(ValidationError):
            type(report).model_validate({**report.wire(), "hindsight": wrong})
    changed = bars.copy()
    # A missing minute immediately fails the relevant book, even if later
    # sessions contain complete paths. Other methods retain their diagnostics.
    changed[8, :, 25, :] = np.nan
    changed[8, :, 51, :] = np.nan
    with pytest.raises(ValueError, match="complete"):
        strategy([])
    poor = Book("boost", [Decimal(0)])
    poor.place(0, "DEMOA", changed[8, 0], 0)
    with pytest.raises(ValueError, match="complete"):
        strategy([poor.report()])
    broken = tuple(poor.report() if t.method == "boost" else t for t in report.trials)
    with pytest.raises(ValueError, match="Incomplete methods"):
        checked([report.model_copy(update={"trials": broken})])


def test_forecast_coverage_preserves_unpriced_labels(tmp_path):
    p = make_fixture(tmp_path / "data", news=False, test_days=1)
    plan = read_plan(p)
    bars, _ = inputs(p.parent, plan)
    bars[:] = 10.0
    # The shock belongs to the final held-out exit, after every refit.
    bars[-1, 0, 371, :2] = 11
    bars[-1, 2, 22, :] = np.nan
    report = engine.evaluate("a" * 64, plan, bars, (), WORKER)
    assert report.hindsight == (None,)
    render([report], tmp_path / "partial.png")
    assert report.scores[0].rows == 44
    assert report.zero_mae == pytest.approx(mean([0] * 43 + [1000]))
    assert all(t.totals is not None for t in report.trials)
    with pytest.raises(ValidationError, match="above the one-share bound"):
        type(report).model_validate({**report.wire(), "hindsight": [0.0]})
