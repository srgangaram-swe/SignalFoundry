"""Independent price-path and cash-flow reference for the one-share example.

Read the checksummed CSV a second time. Estimate ridge via unscaled covariance,
sort deviations from scratch and use a signed cash account, independently of
the production replay and online quantile. Publish aggregate results only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from typing import Any
from zoneinfo import ZoneInfo

from signal_foundry.boundary import read_file
from signal_foundry.trading.backtest import Run, Tape
from signal_foundry.trading.local_data import LocalPlan, load_plan

Point = tuple[datetime, Decimal, Decimal]
Day = list[Point]
FEE = Decimal("0.001")
MODELS = (
    "ridge",
    "momentum",
    "mean_reversion",
    "selective_momentum",
    "selective_reversion",
)


def close(actual: float, expected: Decimal | float) -> None:
    if not math.isclose(actual, float(expected), rel_tol=1e-11, abs_tol=1e-9):
        raise ValueError("Reference value differs from price path")


def read_days(plan: LocalPlan, raw: bytes) -> list[Day]:
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    zone = ZoneInfo("America/New_York")
    by_time = {
        datetime.fromisoformat(r["timestamp"]).replace(tzinfo=zone): r for r in rows
    }
    if list(by_time) != sorted(by_time) or len(rows) != len(by_time):
        raise ValueError("Unordered minute input")
    days = []
    for session in plan.sessions:
        at = session.opening
        day = []
        while at < session.closing:
            r = by_time[at]
            if Decimal(r["volume"]) <= 0:
                raise ValueError("Incomplete price history")
            day.append((at, Decimal(r["open"]), Decimal(r["close"])))
            at += timedelta(minutes=1)
        days.append(day)
    return days


def deviation(day: Day, i: int) -> Decimal:
    closes = [c for _, _, c in day[i - 21 : i - 1]]
    return (closes[-1] / (sum(closes, Decimal(0)) / 20) - 1) * 10000


def fit(days: list[Day]) -> tuple[float, float]:
    sample = [
        (float(deviation(d, i)), float(10000 * (d[i + 5][1] / d[i][1] - 1)))
        for d in days
        for i in range(21, len(d) - 14, 6)
    ]
    x = fmean(v for v, _ in sample)
    y = fmean(v for _, v in sample)
    var = sum((v - x) ** 2 for v, _ in sample)
    slope = (
        sum((u - x) * (v - y) for u, v in sample) / (1.1 * var) if var > 1e-20 else 0.0
    )
    return y - slope * x, slope


def band(days: list[Day]) -> int:
    values = sorted(abs(deviation(d, i)) for d in days for i in range(21, len(d) - 10))
    return max(30, math.ceil(values[math.ceil(0.9 * len(values)) - 1]))


def validation(days: list[Day], tape: Tape) -> list[dict[str, Any]]:
    """Check each training-only threshold and fold P&L, including order caps."""
    used = dict.fromkeys(MODELS[1:], 0)
    rows = []
    for i, (day, fold) in enumerate(
        zip(days[3:], tape.calibration.validation, strict=True), 3
    ):
        threshold = band(days[:i])
        if (
            fold.training_days != i
            or fold.band_bps != threshold
            or day[0][0].date().isoformat() != fold.day
        ):
            raise ValueError("Validation used different windows")
        scores = {}
        for model in used:
            sign = 1 if model.endswith("momentum") else -1
            selective = model.startswith("selective_")
            position = False
            net = Decimal(0)
            for j in range(21, len(day) - 9):
                price = day[j][1]
                entry = threshold if selective else 10
                limit = 0 if position and selective else entry
                long = j < len(day) - 10 and sign * deviation(day, j) > limit
                if long and not position and used[model] < 50 and price <= 100:
                    position = True
                    net -= price * (1 + FEE)
                elif position and not long:
                    if price > 100:
                        raise ValueError("Validation exit exceeded the notional cap")
                    position = False
                    used[model] += 1
                    net += price * (1 - FEE)
            close(getattr(fold, model), net)
            scores[model] = float(net)
        rows.append(dict(day=fold.day, band_bps=threshold, net=scores))
    return rows


def check_run(
    record: Run,
    tape: Tape,
    days: list[Day],
    intercept: float,
    slope: float,
    cutoff: int,
) -> dict[str, Any]:
    """Re-derive every trade, every open mark, daily denominator and cost."""
    model = record.model
    cash = peak = dd = fees = Decimal(0)
    index = completed = target_days = active = minutes = 0
    size_blocks = budget_blocks = 0
    entry: int | None = None
    daily = []
    for frame, d, result in zip(tape.dates, days, record.daily, strict=True):
        initial = cash
        start_fees, start_minutes = fees, minutes
        if (
            frame.day != d[0][0].date().isoformat()
            or frame.first != index
            or frame.last != index + len(d) - 1
        ):
            raise ValueError("Unexpected session boundary")
        day_trades = completed
        upper = sum(
            (max(Decimal(0), b[1] - a[1]) for a, b in zip(d, d[1:], strict=False)),
            Decimal(0),
        )
        close(frame.upper_usd, upper)
        close(frame.passive, d[-10][1] * (1 - FEE) - d[21][1] * (1 + FEE))
        for i, (at, price, _) in enumerate(d):
            if tape.times[index] != at:
                raise ValueError("Unexpected timestamp")
            close(tape.prices[index], price)
            buy = False
            if model == "ridge":
                buy = entry is not None and index - entry < 5
                if i >= 21 and i + 5 <= len(d) - 10 and (i - 21) % 6 == 0:
                    buy = intercept + slope * float(deviation(d, i)) > 10 + 20 / 0.999
            elif 21 <= i < len(d) - 10:
                limit = (
                    (cutoff if entry is None else 0)
                    if model.startswith("selective_")
                    else 10
                )
                signed = deviation(d, i) * (1 if model.endswith("momentum") else -1)
                buy = signed > limit
            if buy and entry is None:
                if price > 100:
                    size_blocks += 1
                elif completed >= 50:
                    budget_blocks += 1
                else:
                    entry = index
                    cash -= price * (1 + FEE)
                    fees += price * FEE
            elif not buy and entry is not None:
                cash += price * (1 - FEE)
                fees += price * FEE
                trip = record.deals[completed]
                if (entry, index) != (trip.opened, trip.closed):
                    raise ValueError("Unexpected entry or exit")
                basis = d[i - (index - entry)][1]
                if price > 100:
                    raise ValueError("Exit exceeded the notional cap")
                close(trip.gross, price - basis)
                close(trip.net, price * (1 - FEE) - basis * (1 + FEE))
                close(trip.cumulative, cash)
                close(trip.fee, (basis + price) * FEE)
                minutes += index - entry
                completed += 1
                entry = None
            equity = cash + (price if entry is not None else 0)
            if max(Decimal(0), initial) - equity >= 25:
                raise ValueError("Study crossed its stop")
            peak = max(peak, equity)
            dd = min(dd, equity - peak)
            close(record.values[index], equity)
            index += 1
        start = 500 + initial
        pct = 100 * (cash - initial) / start
        close(result.opening_equity, start)
        close(result.pct, pct)
        close(result.net, cash - initial)
        close(result.costs, fees - start_fees)
        close(result.gross, cash - initial + fees - start_fees)
        if (
            entry is not None
            or result.trades != completed - day_trades
            or result.exposed_minutes != minutes - start_minutes
            or result.possible != (upper * 100 >= 5 * start)
            or result.reached != (pct >= 5)
        ):
            raise ValueError("Daily result differs")
        target_days += int(pct >= 5)
        active += int(completed != day_trades)
        daily.append(float(pct))
    if (
        completed != len(record.deals)
        or index != len(record.values)
        or index != len(tape.times)
        or index != len(tape.prices)
        or record.budget_blocks != budget_blocks
        or record.size_blocks != size_blocks
    ):
        raise ValueError("Unreconciled trade, mark or limit")
    close(record.costs, fees)
    close(record.drawdown, dd)
    return dict(
        model=model,
        net=float(cash),
        cost=float(fees),
        gross=float(cash + fees),
        double_cost_net=float(cash - fees),
        daily_pct=daily,
        active_days=active,
        target_days=target_days,
        round_trips=completed,
        drawdown=float(dd),
        minutes_held=minutes,
        size_blocks=record.size_blocks,
        budget_blocks=record.budget_blocks,
    )


def verify(directory: Path) -> list[dict[str, Any]]:
    """Consume one private study and SYMBOL.json reports from the CLI."""
    plan = load_plan(directory / "study.json")
    if (plan.window, plan.cost_bps_per_side, plan.threshold_bps) != (20, 10, 10):
        raise ValueError("Expected the reference study profile")
    split = sum(s.closing <= plan.selection_end for s in plan.sessions)
    output = []
    for symbol, digest in zip(plan.symbols, plan.digests, strict=True):
        raw = read_file(directory / (symbol + ".csv"))
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Source identity changed")
        tape = Tape.model_validate_json(read_file(directory / (symbol + ".json")))
        if (
            tape.symbol != symbol
            or tape.starting_equity != 500
            or tape.quantity != 1
            or tape.fee_bps != 10
            or tape.window != 20
            or tape.sessions != len(plan.sessions) - split
            or tape.calibration.training_days != split
            or tape.passive_net is None
            or tuple(r.model for r in tape.runs) != MODELS
        ):
            raise ValueError("Incomparable run")
        data = read_days(plan, raw)
        training, test = data[:split], data[split:]
        close(tape.hurdle_bps, 10 + 20 / 0.999)
        close(tape.passive_net, math.fsum(day.passive for day in tape.dates))
        checks = validation(training, tape)
        cutoff = band(training)
        if cutoff != tape.calibration.band_bps:
            raise ValueError("Wrong frozen threshold")
        alpha, beta = fit(training)
        reports = [check_run(r, tape, test, alpha, beta, cutoff) for r in tape.runs]
        output.append(
            dict(
                symbol=symbol,
                source_sha256=digest,
                entry_bps=cutoff,
                test_dates=[d.day for d in tape.dates],
                training_days=split,
                validation=checks,
                test_minutes=len(tape.times),
                ceiling_usd=[d.upper_usd for d in tape.dates],
                passive_net=tape.passive_net,
                results=reports,
            )
        )
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", nargs="+", type=Path)
    args = p.parse_args()
    results = [row for path in args.directories for row in verify(path)]
    payload = dict(
        schema="return-reference-1",
        historical_only=True,
        one_way_bps=10,
        starting_usd=500,
        order_usd_limit=100,
        shares=1,
        max_orders=100,
        target_pct=5,
        results=results,
    )
    print(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
