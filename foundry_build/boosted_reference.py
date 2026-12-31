"""Verify archived six-model results under the original study definition."""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path
from typing import Any

from foundry_build.daily_reference import (
    BASELINES,
    BLOCK,
    BUNDLE,
    DRAWS,
    SEED,
    Vector,
    changes,
    paired_interval,
    portfolio_metrics,
)
from signal_foundry.contracts import ResearchEvidence, ResearchRequest
from signal_foundry.leaderboard import DailyScore, rank_daily
from signal_foundry.store import Store

MODELS = (
    "ridge",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "xgboost",
    "catboost",
)
STYLES = ("long_only_topk", "long_short")
# Six candidates and two controls vs passive. Each non-Ridge row vs Ridge.
PAIRS = 2 * (8 + 7)


def profile(name: str, strategy: str) -> ResearchRequest:
    """Recover the historical request for comparison only. Never dispatch it."""
    if name not in MODELS or strategy not in STYLES:
        raise ValueError("Unexpected comparison model")
    params: dict[str, int | float] = {}
    if name in ("extra_trees", "random_forest"):
        params["n_estimators"] = 24
    elif name != "ridge":
        params["max_iter" if name == "gradient_boosting" else "n_estimators"] = 48
        params["max_depth"] = 4
        params["learning_rate"] = 0.05
    return ResearchRequest.model_validate_json(
        json.dumps(
            dict(
                data=dict(kind="bundle", bundle_id=BUNDLE, benchmark="AAPL"),
                model=dict(
                    name=name,
                    parameters=[dict(name=k, value=v) for k, v in params.items()],
                ),
                strategy=strategy,
                costs=dict(rebalance_days=5),
            )
        )
    )


def _curve(report: ResearchEvidence, score: DailyScore) -> Vector:
    equity = next(t for t in report.tables if t.name == "equity_" + score.model)
    return changes(equity, score)


def summarize(store: Store, strategy: str) -> dict[str, Any]:
    """Keep the baselines, compare paired daily changes and refuse missing jobs."""
    board = rank_daily(store)
    if board.completed != 6 or board.omitted or len(board.cohorts) != 1:
        raise ValueError("Use a complete six-job store")
    g = board.cohorts[0]
    if (
        g.strategy != strategy
        or g.rebalance_days != 5
        or g.passive is None
        or len(g.scores) != 8
        or {v.model for v in g.scores} != set(MODELS) | BASELINES
    ):
        raise ValueError("Inconsistent comparison cohort")
    reference = next(v for v in g.scores if v.model == "ridge")
    base = store.evidence(reference.job_id)
    ridge = _curve(base, reference)
    hold = g.passive
    scores = []
    for score in g.scores:
        report = store.evidence(score.job_id)
        if (
            report.request != profile(report.request.model.name, strategy)
            or report.code_hash != base.code_hash
            or report.environment_hash != base.environment_hash
        ):
            raise ValueError("Unexpected learner configuration or runtime")
        result = portfolio_metrics(report, score, hold, PAIRS)
        result["vs_ridge_bps"] = paired_interval(_curve(report, score) - ridge, PAIRS)
        scores.append(result)
    return dict(
        strategy=strategy,
        start=g.first,
        end=g.last,
        sessions=g.sessions,
        hold=dict(
            return_net=hold.net,
            max_drawdown=hold.drawdown,
            best_day=hold.best_day,
            worst_day=hold.worst_day,
            days_at_target=hold.target_days,
        ),
        scores=scores,
    )


def compare(root: Path) -> dict[str, Any]:
    groups = []
    for name in STYLES:
        path = root / name
        if not (path / "research.sqlite3").is_file():
            raise ValueError("Close both existing stores before exporting")
        with closing(Store(path)) as store:
            groups.append(summarize(store, name))
    for field in ("start", "end", "sessions", "hold"):
        if groups[0][field] != groups[1][field]:
            raise ValueError("Dates or reference holdings differ between groups")
    return dict(
        schema="boosted-comparison-1",
        groups=groups,
        cash=0,
        source=BUNDLE,
        historical_only=True,
        benchmark_excluded="AAPL",
        seed=SEED,
        target_fraction=0.05,
        paired_block_sessions=BLOCK,
        paired_draws=DRAWS,
        family_comparisons=PAIRS,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--archive-profiles",
        action="store_true",
        help="Export the original six-model definitions for inspection only",
    )
    args = parser.parse_args()
    if args.archive_profiles:
        args.root.mkdir(mode=0o700, exist_ok=False)
        for name in MODELS:
            for style in STYLES:
                with (args.root / f"{style}-{name}.json").open("x") as f:
                    f.write(profile(name, style).model_dump_json() + "\n")
        return
    print(json.dumps(compare(args.root), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
