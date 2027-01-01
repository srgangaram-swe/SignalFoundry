"""Cross-check closed-form forecasts and P&L with an independent NumPy replay.

Development only. Read a pinned local study and its CLI result, never a broker.
Require complete sessions for this second implementation. It reconstructs each
decision grid by array index and solves an augmented least-squares system by SVD.
The only outputs are non-reconstructive error and simulation summaries.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from signal_foundry.boundary import read_file
from signal_foundry.trading.local_data import LocalPlan, load_plan
from signal_foundry.trading.models import ForecastScore, SymbolStudy
from signal_foundry.trading.service import PaperResult

Array = NDArray[np.float64]


def _grid(path: Path, plan: LocalPlan, digest: str) -> list[Array]:
    """Independently index a complete Eastern minute grid from the original bytes."""
    payload = read_file(path)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("unverified CSV")
    frame = pd.read_csv(io.BytesIO(payload), index_col="timestamp", parse_dates=True)
    days = []
    for session in plan.sessions:
        minutes = pd.date_range(
            session.day + " " + session.open,
            session.day + " " + session.close,
            inclusive="left",
            freq="min",
        )
        rows = frame.reindex(minutes)
        if rows.isna().any().any() or (rows["volume"] <= 0).any():
            raise ValueError("reference requires complete traded minutes")
        closes = rows["close"].to_numpy(dtype=np.float64)
        opens = rows["open"].to_numpy(dtype=np.float64)
        # First decision after W closes, one minute to enter, five to exit.
        # An exit at the start of the ten-minute close buffer is allowed.
        t = np.arange(plan.window, len(minutes) - 15, 6)
        means = np.convolve(closes, np.ones(plan.window) / plan.window, "valid")
        x = 1e4 * (closes[t - 1] / means[t - plan.window] - 1)
        entry, exit_ = opens[t + 1], opens[t + 6]
        days.append(np.column_stack((x, 1e4 * (exit_ / entry - 1), entry, exit_)))
    return days


def _predict(train: Array, target: Array) -> Array:
    center, scale = train[:, 0].mean(), train[:, 0].std()
    if scale < 1e-12:
        return np.full(len(target), train[:, 1].mean(), dtype=np.float64)
    z = (train[:, 0] - center) / scale
    design = np.column_stack((np.ones(len(z)), z))
    penalty = [[0.0, np.sqrt(len(z) * 0.1)]]
    coefficients = np.linalg.lstsq(
        np.vstack((design, penalty)), np.append(train[:, 1], 0), rcond=None
    )[0]
    return np.asarray(
        coefficients[0] + coefficients[1] * (target[:, 0] - center) / scale,
        dtype=np.float64,
    )


def _errors(target: Array, prediction: Array) -> Array:
    returns = target[:, 1]
    return np.column_stack((np.abs(prediction - returns), np.abs(returns)))


def _compare(errors: Array, score: ForecastScore) -> None:
    np.testing.assert_allclose(
        [len(errors), *errors.mean(axis=0)],
        [score.count, score.mae_bps, score.zero_mae_bps],
        atol=1e-8,
        rtol=1e-10,
    )


def _verify(days: list[Array], plan: LocalPlan, row: SymbolStudy) -> list[float]:
    n = sum(s.closing <= plan.selection_end for s in plan.sessions)
    train, test = np.vstack(days[:n]), np.vstack(days[n:])
    _compare(_errors(train, _predict(train, train)), row.training)
    validation = [
        _errors(days[i], _predict(np.vstack(days[:i]), days[i])) for i in range(3, n)
    ]
    _compare(np.vstack(validation), row.validation)
    predicted = _predict(train, test)
    errors = _errors(test, predicted)
    _compare(errors, row.holdout)
    fee = plan.cost_bps_per_side / 1e4
    entry, exit_ = test[:, 2], test[:, 3]
    entered = (predicted - plan.threshold_bps) / 1e4 > ((1 + fee) / (1 - fee) - 1)
    gross, turnover = exit_ - entry, exit_ + entry
    net = gross - fee * turnover
    np.testing.assert_allclose(
        [
            entered.sum(),
            gross[entered].sum(),
            turnover[entered].sum(),
            net[entered].sum(),
            net.sum(),
            (gross - 2 * fee * turnover)[entered].sum(),
            (gross - 3 * fee * turnover)[entered].sum(),
        ],
        [
            row.trades,
            row.gross,
            row.turnover,
            row.net,
            row.always_enter_net,
            row.net_double_cost,
            row.net_triple_cost,
        ],
        atol=1e-8,
        rtol=1e-10,
    )
    # Show each held-out session. Only the pooled score weights by window count.
    boundaries = np.cumsum([len(day) for day in days[n:-1]])
    return [
        float(day[:, 0].mean() - day[:, 1].mean())
        for day in np.split(errors, boundaries)
    ]


def measure(path: Path, result: Path) -> dict[str, Any]:
    """Emit only the fields used by the report. Reject detached results."""
    plan = load_plan(path)
    status = PaperResult.model_validate_json(read_file(result, 65536)).status
    bench = status.workbench
    if (
        status.environment != "offline-study"
        or status.config_identity != plan.identity
        or bench is None
        or bench.study is None
        or bench.source != "local_csv"
        or tuple(s.symbol for s in bench.study.results) != plan.symbols
    ):
        raise ValueError("request and study disagree")
    output = []
    for item, digest in zip(bench.study.results, plan.digests, strict=True):
        days = _grid(path.parent / (item.symbol + ".csv"), plan, digest)
        excess = _verify(days, plan, item)
        output.append(
            {
                "symbol": item.symbol,
                "bars": item.bars,
                "training": item.training.wire(),
                "validation": item.validation.wire(),
                "holdout": item.holdout.wire(),
                "daily_excess_mae_bps": excess,
                "trades": item.trades,
                "gross_usd": item.gross,
                "net_usd": item.net,
                "always_enter_net_usd": item.always_enter_net,
            }
        )
    return {
        "schema": "minute-reference-1",
        "plan": plan.identity,
        "artifact": bench.study.artifact,
        "decision": bench.study.decision,
        "experiment": "Historical simulation",
        "cost_bps_per_side": plan.cost_bps_per_side,
        "hurdle_bps": bench.hurdle_bps,
        "test_dates": [s.day for s in plan.sessions if s.opening >= plan.selection_end],
        "instruments": output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.plan, args.result), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
