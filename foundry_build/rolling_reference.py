"""Verify twenty-minute feature windows and aggregate the locked rolling study.

No time series, price, fit, trade timestamp, order, account or file path is
exported. Shared calendar dates are the only time units for sensitivity checks.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

import numpy as np

from signal_foundry.boundary import read_file
from signal_foundry.trading.backtest import MarkedPath
from signal_foundry.trading.local_data import load_plan, local_bars
from signal_foundry.trading.models import Limits
from signal_foundry.trading.rehearsal import BUFFER, LAG
from signal_foundry.trading.rolling.contracts import HORIZON, RollingReport
from signal_foundry.trading.rolling.grid import LOOKBACK

GROUPS = {
    "active": ("BAC", "F", "T"),
    "transfer": ("CCL", "PFE", "VZ"),
    "original": ("AAPL", "MSFT", "SPY"),
    "bankpair": ("HBAN", "KEY", "SPY"),
    "airpair": ("AAL", "DAL", "SPY"),
    "chips": ("AMD", "NVDA", "INTC"),
    "producers": ("XOM", "CVX", "OXY"),
}
SECTIONS = {
    "development": ("active", "transfer", "original"),
    "market_pairs": ("bankpair", "airpair"),
    "industries": ("chips", "producers"),
}
DATES = ("2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24")
Reports = tuple[RollingReport, ...]


def _reference(directory: Path, report: RollingReport) -> None:
    """Check the joint input clock and recompute peer covariance independently."""
    profile = load_plan(directory / "study.json")
    bars = [
        local_bars(directory, profile, s)[1] for s in (report.symbol, *report.peers)
    ]
    names = GROUPS[directory.name]
    clock = tuple(b.at for b in bars[0])
    n = len(report.times)
    if (
        profile.symbols != names
        or report.peers != tuple(s for s in names if s != report.symbol)
        or n != 1380
        or len(clock) != 3720
        or any(tuple(b.at for b in series) != clock for series in bars)
        or clock[-n:] != report.times
        or tuple(float(b.open) for b in bars[0][-n:]) != report.prices
        or profile.threshold_bps != 10
        or report.fee_bps != 10
        or profile.selection_end != report.times[0]
        or report.unavailable
        or tuple(d.day for d in report.dates) != DATES
        or len(report.blocks) != 11
        or len(report.longer.blocks) != 11
        or len(report.points) != 248
        or len(report.longer.points) != 228
    ):
        raise ValueError("Incomplete or changed reference market")
    close = np.array([[float(b.close) for b in series] for series in bars]).T
    ends = np.arange(9, len(close), 5)
    # The first close of one day and the last close of the previous day
    # are never a pair. All earlier regular dates have 390 minutes.
    ends = ends[ends % 390 != 4]
    moves = 10000 * (close[ends] / close[ends - 5] - 1)
    for p in report.points:
        t = len(clock) - n + p.opened
        window = moves[ends <= t - 2][-120:]
        before = bars[0][t - 21 : t - 1]
        after = bars[0][t : t + 5]
        if (
            len(window) != p.pairs
            or float(before[-1].close) != p.reference
            or float(min(b.low for b in before)) != p.previous_low
            or float(max(b.high for b in before)) != p.previous_high
            or float(min(b.low for b in after)) != p.low
            or float(max(b.high for b in after)) != p.high
        ):
            raise ValueError("The forecast range does not match the input tape")
        np.testing.assert_allclose(np.cov(window, rowvar=False), p.cov_bps2, atol=1e-9)
        np.testing.assert_allclose(
            np.corrcoef(window, rowvar=False), p.correlation, atol=1e-9
        )
        np.testing.assert_allclose(window[-1], p.trailing_bps, atol=1e-8)
        np.testing.assert_allclose(
            window[-1, 1:] @ p.peer_weights, p.peer_move_bps, atol=1e-8
        )


def _bands(
    records: Reports, method: Literal["trailing", "svr", "centered"]
) -> dict[str, Any]:
    widths = []
    below = above = either = 0
    for report in records:
        for p in report.points:
            low, high = (
                (p.previous_low, p.previous_high)
                if method == "trailing"
                else (p.support, p.resistance)
            )
            if method == "centered":
                half = (high - low) / 2
                low, high = p.reference - half, p.reference + half
            below += int(p.low < low)
            above += int(p.high > high)
            either += int(p.low < low or p.high > high)
            widths.append(10000 * (high - low) / p.reference)
    return dict(below=below, above=above, either=either, mean_width_bps=fmean(widths))


def _money(paths: list[MarkedPath], capital: float) -> dict[str, Any]:
    """Sum equal, independent accounts. Do not reuse cash across symbols."""
    deals = [deal for path in paths for deal in path.deals]
    curve = np.asarray([p.values for p in paths]).sum(axis=0)
    daily = [
        math.fsum(d.net for d in day)
        for day in zip(*(p.daily for p in paths), strict=True)
    ]
    gross = math.fsum(t.gross for t in deals)
    cost = math.fsum(t.fee for t in deals)
    net = gross - cost
    if not (
        math.isclose(net, float(curve[-1]), abs_tol=1e-8)
        and math.isclose(net, sum(daily), abs_tol=1e-8)
    ):
        raise ValueError("Account totals disagree")
    return dict(
        trades=len(deals),
        wins=sum(t.net > 0 for t in deals),
        active=sum(bool(p.deals) for p in paths),
        gross=gross,
        costs=cost,
        net=net,
        net_double_cost=net - cost,
        return_pct=100 * net / capital,
        break_even_bps=None if cost == 0 else 10 * gross / cost,
        max_drawdown_usd=float((curve - np.maximum.accumulate(curve)).min()),
        size_blocks=sum(p.size_blocks for p in paths),
        budget_blocks=sum(p.budget_blocks for p in paths),
        exposure_minutes=sum(d.exposed_minutes for p in paths for d in p.daily),
        target_days=sum(d.reached for p in paths for d in p.daily),
        by_date_usd=daily,
    )


def _errors(records: Reports, minutes: int) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for stock in records:
        if minutes == 5:
            actual = np.array([p.actual_bps for p in stock.points])
            for exp in stock.experiments:
                if exp.forecasts_bps:
                    groups[exp.model + "_" + exp.features].extend(
                        np.abs(actual - exp.forecasts_bps)
                    )
        else:
            actual = np.array([v.actual_bps for v in stock.longer.points])
            for name in ("own", "peers"):
                rows = np.array(
                    [p.own if name == "own" else p.peers for p in stock.longer.points]
                )
                for i, method in enumerate(("ridge", "forest", "histogram")):
                    groups[method + "_" + name].extend(np.abs(actual - rows[:, i]))
                groups["ensemble_" + name].extend(np.abs(actual - rows.mean(axis=1)))
        groups["zero"].extend(np.abs(actual))
    return {
        key: dict(mae=fmean(a), p90=float(np.quantile(a, 0.9)))
        for key, a in groups.items()
    }


def perfect_timing(prices: Iterable[float], fee_bps: int, cap: Decimal) -> Decimal:
    """Maximize one-share realized P&L with hindsight, starting and ending flat.

    Only fills at or below the order cap are allowed. Ignore loss and order
    budgets to overstate attainable results. Two states, O(T) time, O(1) space.
    This post-run diagnostic is never available to the learner or simulator.
    """
    if not 0 <= fee_bps < 10000 or cap <= 0:
        raise ValueError("Invalid timing assumptions")
    fee = Decimal(fee_bps) / 10000
    flat, long = Decimal(0), Decimal("-Infinity")
    for item in prices:
        price = Decimal(str(item))
        if not price.is_finite() or price <= 0:
            raise ValueError("Expected finite positive prices")
        if price <= cap:
            flat, long = (
                max(flat, long + price * (1 - fee)),
                max(long, flat - price * (1 + fee)),
            )
    return flat


def _opportunity(records: Reports) -> dict[str, Any]:
    """Keep only cross-session bounds. No prices or optimal trades are published."""
    limits = Limits()
    cap = limits.maximum_order_notional
    target = limits.maximum_position_notional * Decimal("0.05")
    charged, free = [], []
    for r in records:
        paths = [e.path for e in r.experiments] + [v.path for v in r.longer.policies]
        for i, day in enumerate(r.dates):
            grid = r.prices[
                day.first + LOOKBACK + LAG : day.last + 2 - BUFFER : HORIZON
            ]
            upper = perfect_timing(grid, r.fee_bps, cap)
            if any(p.daily[i].net > float(upper) + 1e-8 for p in paths):
                raise ValueError("Ledger exceeded the one-share hindsight bound")
            charged.append(upper)
            free.append(perfect_timing(grid, 0, cap))
    return dict(
        stock_days=len(charged),
        starting_target_usd=float(target),
        best_after_fees_usd=float(max(charged)),
        best_free_usd=float(max(free)),
        no_profitable_round_trip=charged.count(Decimal(0)),
        days_at_target=sum(v >= target for v in charged),
        days_at_target_free=sum(v >= target for v in free),
    )


def study_identity(records: Reports) -> dict[str, Any]:
    """Check all groups together, even those without a symbol in common."""
    if not records:
        raise ValueError("Missing study reports")
    first = records[0]
    if any(
        r.version != first.version
        or r.worker != first.worker
        or r.build != first.build
        or r.backends != first.backends
        or r.unavailable != first.unavailable
        for r in records
    ):
        raise ValueError("Mixed worker or model inventory across study groups")
    if first.version == "rolling-1":
        return {"schema": "paired-forecasts-1", "backends": first.backends}
    return {
        "schema": "paired-forecasts-2",
        "report_version": first.version,
        "build": first.build,
        "worker": first.worker,
        "backends": first.backends,
    }


def cohort(records: Reports) -> dict[str, Any]:
    if not records or len({r.symbol for r in records}) != len(records):
        raise ValueError("Expected distinct focal symbols")
    study_identity(records)
    if any(
        r.times != records[0].times or r.fee_bps != 10 or r.starting_equity != 500
        for r in records
    ):
        raise ValueError("Mixed calendars, costs, software or starting equity")
    capital = sum(r.starting_equity for r in records)
    paths: dict[tuple[int, str, str], list[MarkedPath]] = defaultdict(list)
    train: dict[str, list[float]] = defaultdict(list)
    for record in records:
        for e in record.experiments:
            paths[5, e.model, e.features].append(e.path)
            if e.training_mae_bps is not None:
                train[e.model + "_" + e.features].extend(e.training_mae_bps)
        for v in record.longer.policies:
            paths[30, v.exit_rule, v.features].append(v.path)
        for refit in record.longer.blocks:
            train["ensemble_own"].append(refit.own_training_mae)
            train["ensemble_peers"].append(refit.peer_training_mae)
    if any(len(x) != len(records) for x in paths.values()):
        raise ValueError("Different sets of model results")
    blocks = [b for r in records for b in r.blocks]
    return dict(
        symbols=[r.symbol for r in records],
        starting_usd=capital,
        hindsight=_opportunity(records),
        decisions_5m=sum(len(r.points) for r in records),
        decisions_30m=sum(len(r.longer.points) for r in records),
        fits_per_feature_set=len(blocks),
        mean_train_mae_bps={k: fmean(v) for k, v in train.items()},
        neural_loss_by_epoch=np.mean([b.neural_loss for b in blocks], axis=0).tolist(),
        q_final_max_change=np.max([b.q_change_bps for b in blocks], axis=0).tolist(),
        errors_5m=_errors(records, 5),
        errors_30m=_errors(records, 30),
        svr=_bands(records, "svr"),
        trailing=_bands(records, "trailing"),
        centered=_bands(records, "centered"),
        cash_net_usd=0,
        decisions=[
            dict(minutes=t, model=model, features=features, **_money(p, capital))
            for (t, model, features), p in sorted(paths.items())
        ],
    )


def summarize(root: Path, replays: Path) -> dict[str, Any]:
    """Match every aggregate to a validated report and hash-checked source triple."""
    records: dict[str, Reports] = {}
    manifest = {}
    for key, names in GROUPS.items():
        targets = names[:2] if key in SECTIONS["market_pairs"] else names
        rows = []
        for symbol in targets:
            row = RollingReport.model_validate_json(
                read_file(replays / (symbol + ".json"))
            )
            if row.symbol != symbol:
                raise ValueError("The saved symbol changed")
            _reference(root / key, row)
            rows.append(row)
        records[key] = tuple(rows)
        manifest[key] = load_plan(root / key / "study.json").identity
    groups = {
        k: tuple(r for name in v for r in records[name]) for k, v in SECTIONS.items()
    }
    groups["new_names"] = groups["market_pairs"] + groups["industries"]
    identity = study_identity(tuple(r for batch in records.values() for r in batch))
    return dict(
        **identity,
        dates=list(DATES),
        study_hashes=manifest,
        historical_only=True,
        seed=42,
        fee_bps_per_side=10,
        cohorts={name: cohort(batch) for name, batch in groups.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("replays", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.profiles, args.replays),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
