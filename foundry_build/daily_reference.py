"""Audit eight local WIKI jobs and emit aggregate daily comparisons only.

Run offline on the closed evidence store. Retain every predeclared cell and
never serialize a market observation, model fit, private path or job ID.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from signal_foundry.contracts import EvidenceTable, ResearchEvidence, ResearchRequest
from signal_foundry.leaderboard import Cohort, DailyScore, rank_daily
from signal_foundry.store import Store

BUNDLE = "63bc9af39ed5199cf4027355163c95767c8530b31af9d986a9e7a18006c0e26f"
GRID = {
    ("long_short", 5),
    ("long_short", 20),
    ("long_only_topk", 5),
    ("long_only_topk", 20),
}
BASELINES = {"historical_mean", "momentum_baseline"}
MODELS = {"ridge", "linear", "lasso", "huber", "random_forest"}
DRAWS = 10000
BLOCK = 20
SEED = 42
PAIRS = 16
Vector = NDArray[np.float64]


def paired_interval(values: Vector, comparisons: int = PAIRS) -> list[float]:
    """Paired mean difference, circular block bootstrap, in basis points.

    Use the same start indices for each same-length series. Generate block
    sums via a doubled prefix, keeping simulations bounded to 10,000 by 104.
    Apply the Bonferroni correction over the specified comparisons.
    """
    n = len(values)
    if (
        n < BLOCK
        or n > 2048
        or not np.isfinite(values).all()
        or not 1 <= comparisons <= 32
    ):
        raise ValueError("Expected complete, finite matched sessions")
    rng = np.random.default_rng(SEED)
    whole, rem = divmod(n, BLOCK)
    prefix = np.cumsum(np.r_[0.0, values, values[:BLOCK]])
    starts = rng.integers(0, n, size=(DRAWS, whole))
    ends = rng.integers(0, n, size=DRAWS)
    sums = (prefix[starts + BLOCK] - prefix[starts]).sum(axis=1)
    sums += prefix[ends + rem] - prefix[ends]
    tail = 0.025 / comparisons
    bounds = np.quantile(sums / n, [tail, 1 - tail])
    return [round(10000 * float(x), 6) for x in (bounds[0], values.mean(), bounds[1])]


def changes(curve: EvidenceTable, score: DailyScore) -> Vector:
    """Independently check compounded return and the worst peak-to-trough fall."""
    col = [c.name for c in curve.columns].index("cumulative_return")
    levels = np.array([1.0] + [1.0 + float(str(row[col])) for row in curve.rows])
    if (
        not np.isfinite(levels).all()
        or levels.min() <= 0
        or curve.total_rows != len(curve.rows)
        or len(levels) <= 1
    ):
        raise ValueError("Invalid daily equity for comparison")
    returns: Vector = np.diff(levels) / levels[:-1]
    drawdown = (levels / np.maximum.accumulate(levels) - 1).min()
    for actual, expected in (
        (returns.max(), score.best_day),
        (returns.min(), score.worst_day),
        (np.prod(1 + returns) - 1, score.net),
        (drawdown, score.drawdown),
    ):
        if not math.isclose(float(actual), expected, abs_tol=1e-11):
            raise ValueError("Daily leaderboard does not reconcile")
    return returns


def check_profile(request: ResearchRequest) -> None:
    params = []
    if request.model.name == "random_forest":
        params.append({"name": "n_estimators", "value": 24})
    expected = ResearchRequest.model_validate_json(
        json.dumps(
            {
                "data": {"kind": "bundle", "bundle_id": BUNDLE, "benchmark": "AAPL"},
                "model": {"name": request.model.name, "parameters": params},
                "strategy": request.strategy,
                "costs": {"rebalance_days": request.costs.rebalance_days},
            }
        )
    )
    if expected != request:
        raise ValueError("Unexpected research profile")


def metrics(
    report: ResearchEvidence, score: DailyScore, passive: DailyScore
) -> dict[str, Any]:
    """Return scalar portfolio and fit diagnostics for one verified comparison."""
    check_profile(report.request)
    return portfolio_metrics(report, score, passive, PAIRS)


def portfolio_metrics(
    report: ResearchEvidence, score: DailyScore, passive: DailyScore, comparisons: int
) -> dict[str, Any]:
    """Summarize the matched equity and diagnostics after checking a profile."""
    tables = {table.name: table for table in report.tables}
    active = changes(tables["equity_" + score.model], score)
    hold = changes(tables["passive_reference"], passive)
    if active.shape != hold.shape:
        raise ValueError("Unequal passive comparison")
    learning = tables["learning"]
    fields = [col.name for col in learning.columns]
    fits = [row for row in learning.rows if row[fields.index("model")] == score.model]
    comparison = tables["comparison"]
    measures = [c.name for c in comparison.columns]
    (model_row,) = [
        row for row in comparison.rows if row[measures.index("model")] == score.model
    ]
    return dict(
        model=score.model,
        baseline=score.baseline,
        return_net=score.net,
        max_drawdown=score.drawdown,
        best_day=score.best_day,
        worst_day=score.worst_day,
        days_at_target=score.target_days,
        invested_days=score.invested_days,
        days_above_zero=int(np.sum(active > 0)),
        volatility_daily=float(active.std(ddof=1)),
        p05_daily=float(np.quantile(active, 0.05)),
        median_daily=float(np.median(active)),
        mean_daily=float(active.mean()),
        vs_hold_bps=paired_interval(active - hold, comparisons),
        folds=len(fits),
        training_warnings=sum(
            int(float(str(row[fields.index("training_warning_count")] or 0)))
            for row in fits
        ),
        **{
            name: model_row[measures.index(name)]
            for name in (
                "average_turnover",
                "average_gross_exposure",
                "transaction_cost_impact",
            )
        },
    )


def compare(store: Store, group: Cohort) -> dict[str, Any]:
    full = (group.strategy, group.rebalance_days) == ("long_short", 5)
    expected = BASELINES | (MODELS if full else {"ridge"})
    hold = group.passive
    if (
        len(group.scores) != len(expected)
        or {v.model for v in group.scores} != expected
        or hold is None
    ):
        raise ValueError("A model or passive control is missing")
    return dict(
        strategy=group.strategy,
        rebalance_days=group.rebalance_days,
        start=group.first,
        end=group.last,
        sessions=group.sessions,
        hold=dict(
            return_net=hold.net,
            max_drawdown=hold.drawdown,
            best_day=hold.best_day,
            worst_day=hold.worst_day,
            days_at_target=hold.target_days,
        ),
        scores=[metrics(store.evidence(s.job_id), s, hold) for s in group.scores],
    )


def summarize(store: Store) -> dict[str, Any]:
    board = rank_daily(store)
    groups = sorted(board.cohorts, key=lambda c: (c.rebalance_days, c.strategy))
    if (
        board.completed != 8
        or board.omitted
        or len(groups) != len(GRID)
        or {(c.strategy, c.rebalance_days) for c in groups} != GRID
    ):
        raise ValueError("Expected all eight fixed daily jobs in an isolated store")
    return dict(
        schema="daily-sensitivity-1",
        historical_only=True,
        source=BUNDLE,
        benchmark_excluded="AAPL",
        seed=SEED,
        cash=0,
        target_fraction=0.05,
        paired_block_sessions=BLOCK,
        paired_draws=DRAWS,
        family_comparisons=PAIRS,
        groups=[compare(store, group) for group in groups],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    state = parser.parse_args().state
    if not (state / "research.sqlite3").is_file():
        raise ValueError("Supply an existing local research store")
    with closing(Store(state)) as store:
        print(json.dumps(summarize(store), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
