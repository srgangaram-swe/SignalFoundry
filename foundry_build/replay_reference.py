"""Independent cross-check on complete local sessions for the two published cases.

Read the owner-selected source bytes again. Recompute each signal from scratch,
use signed cash flows and compare every matched entry, exit and charge. This
bounded reference deliberately rejects gaps, non-default sizing or unresolved
inventory. It cannot attest to execution quality or authorize orders.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from signal_foundry.boundary import decode, read_file
from signal_foundry.trading.local_data import load_plan
from signal_foundry.trading.models import Limits
from signal_foundry.trading.rehearsal import ReplayView

NY = ZoneInfo("America/New_York")
ONE = timedelta(minutes=1)


def _same(actual: float, expected: Decimal) -> None:
    if not math.isclose(actual, float(expected), rel_tol=1e-12, abs_tol=1e-10):
        raise ValueError("Published amount differs from the cash-flow reference")


def check(
    plan: dict[str, Any],
    minutes: dict[str, tuple[Decimal, Decimal, Decimal]],
    row: dict[str, Any],
) -> dict[str, Any]:
    """O(n * window) independent arithmetic for the complete one-share example."""
    cash = Decimal(0)
    gross = Decimal(0)
    turnover = Decimal(0)
    benchmark = Decimal(0)
    charge = Decimal("0.001")
    peak = loss = Decimal(0)
    by_date: dict[str, float] = {}
    blocks = budget = closed = opportunities = 0
    for day in plan["sessions"]:
        opening = datetime.fromisoformat(day["date"] + "T" + day["open"]).replace(
            tzinfo=NY
        )
        if opening < datetime.fromisoformat(plan["selection_end"]):
            continue
        close = datetime.fromisoformat(day["date"] + "T" + day["close"]).replace(
            tzinfo=NY
        )
        count = (close - opening) // ONE
        if count <= 31:
            raise ValueError("Session is too short for this reference")
        previous = cash
        series = [
            minutes[(opening + i * ONE).strftime("%Y-%m-%d %H:%M:%S")]
            for i in range(count)
        ]
        if any(item[2] <= 0 for item in series):
            raise ValueError("Reference requires complete traded sessions")
        initial = series[21][0]
        final = series[-10][0]
        benchmark += final * (1 - charge) - initial * (1 + charge)
        paid = None
        entry = ""
        for i in range(21, count - 9):
            opportunities += 1
            prices = [c for _, c, _ in series[i - 21 : i - 1]]
            gap = prices[-1] * 20 - sum(prices)
            sign = 1 if row["rule"] == "momentum" else -1
            long = sign * gap * 1000 > sum(prices) and i < count - 10
            price = series[i][0]
            instant = (
                (opening + i * ONE).astimezone(UTC).isoformat().replace("+00:00", "Z")
            )
            if long and paid is None:
                if price > 100:
                    blocks += 1
                elif closed >= 50:
                    budget += 1
                else:
                    paid = price
                    entry = instant
                    turnover += price
                    cash -= price * (1 + charge)
            elif not long and paid is not None:
                if price > 100 or closed >= len(row["trades"]):
                    raise ValueError("Missing or ineligible exit")
                trip = row["trades"][closed]
                if (entry, instant, "close" if i == count - 10 else "signal") != (
                    trip["entry"],
                    trip["exit"],
                    trip["reason"],
                ):
                    raise ValueError("Round-trip time or cause differs")
                _same(trip["gross"], price - paid)
                _same(trip["net"], price * (1 - charge) - paid * (1 + charge))
                _same(trip["cost"], (paid + price) * charge)
                gross += price - paid
                cash += price * (1 - charge)
                peak = max(peak, cash)
                loss = min(loss, cash - peak)
                turnover += price
                paid = None
                closed += 1
        if paid is not None:
            raise ValueError("Reference must end flat")
        by_date[day["date"]] = float(cash - previous)
    if (
        row["open_since"]
        or row["halted"]
        or row["missing"]
        or (
            row["size_blocks"],
            row["budget_blocks"],
            row["decisions"],
            len(row["trades"]),
        )
        != (blocks, budget, opportunities, closed)
    ):
        raise ValueError("Incomplete or inconsistent rehearsal")
    for column, expected in {
        "gross": gross,
        "turnover": turnover,
        "costs": charge * turnover,
        "net": cash,
        "passive_net": benchmark,
        "double_cost_net": cash - charge * turnover,
        "triple_cost_net": cash - 2 * charge * turnover,
        "drawdown": loss,
    }.items():
        _same(row[column], expected)
    return {
        **{k: v for k, v in row.items() if k != "trades"},
        "closed": closed,
        "net_by_date": by_date,
    }


def verify(directory: Path, report: Path) -> list[dict[str, Any]]:
    # Reuse only the wire schemas, not the simulation or source parser. Reject
    # extra fields before projecting any local record into public aggregates.
    local = load_plan(directory / "study.json")
    plan = local.model_dump(mode="json", by_alias=True)
    view = ReplayView.model_validate(decode(read_file(report), 4 << 20))
    sim = view.simulation.model_dump(mode="json")
    if (
        (local.threshold_bps, local.window, local.cost_bps_per_side) != (10, 20, 10)
        or view.simulation.limits != Limits()
        or view.simulation.sessions
        != sum(s.opening >= local.selection_end for s in local.sessions)
    ):
        raise ValueError("Unexpected frozen profile")
    result: list[dict[str, Any]] = []
    for symbol, digest in zip(plan["symbols"], plan["digests"], strict=True):
        if not symbol.isascii() or not symbol.isalpha() or not symbol.isupper():
            raise ValueError("Unexpected symbol")
        raw = read_file(directory / (symbol + ".csv"))
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Source identity changed")
        rows_csv = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        minutes = {
            r["timestamp"]: (
                Decimal(r["open"]),
                Decimal(r["close"]),
                Decimal(r["volume"]),
            )
            for r in rows_csv
        }
        if len(minutes) != len(rows_csv) or sorted(minutes) != list(minutes):
            raise ValueError("Expected strictly increasing minute timestamps")
        rows = [r for r in sim["results"] if r["symbol"] == symbol]
        if [r["rule"] for r in rows] != ["momentum", "mean_reversion"]:
            raise ValueError("Expected both frozen rules in order")
        result.extend(check(plan, minutes, r) for r in rows)
    if len(result) != len(sim["results"]):
        raise ValueError("Unexpected instruments")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("original_result", type=Path)
    parser.add_argument("alternative", type=Path)
    parser.add_argument("alternative_result", type=Path)
    args = parser.parse_args()
    plans = [
        load_plan(directory / "study.json")
        for directory in (args.original, args.alternative)
    ]
    if plans[0].sessions != plans[1].sessions or (
        plans[0].selection_end != plans[1].selection_end
    ):
        raise ValueError("Both samples must cover the same dates and split")
    print(
        json.dumps(
            {
                "schema": "rule-rehearsal-reference-1",
                "historical_only": True,
                "plans": [plan.identity for plan in plans],
                "cost_bps_per_side": 10,
                "share_count": 1,
                "max_orders": 100,
                "max_order_usd": 100,
                "results": verify(args.original, args.original_result)
                + verify(args.alternative, args.alternative_result),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
