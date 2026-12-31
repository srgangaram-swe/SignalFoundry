"""Reprice complete opening windows and retain every failed method explicitly."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from typing import Any

from foundry_build.policy_reference import paired
from signal_foundry.boundary import decode, encode, read_file
from signal_foundry.trading.policy_lab.contracts import PolicyReport
from signal_foundry.trading.policy_lab.history import PolicyHistory, StudyWindow
from signal_foundry.trading.policy_lab.opening_contract import (
    METHODS,
    OpeningFit,
    OpeningOrder,
)
from signal_foundry.trading.policy_lab.plan import CAPITAL, FEE, TARGET

PAIRS = (
    ("volume", "cash"),
    ("volume", "range"),
    ("graph", "cash"),
    ("graph", "common"),
)


def aggregate(orders: list[OpeningOrder], size: int) -> dict[str, Any]:
    """Aggregate net dollars additively. A failed day has no imputed return."""
    if (
        not orders
        or size < 1
        or len(orders) % size
        or len({o.method for o in orders}) != 1
    ):
        raise ValueError("A single method needs complete equal length blocks")
    base = dict(
        method=orders[0].method,
        days=len(orders),
        outcomes=dict(Counter(o.outcome for o in orders)),
    )
    daily = [o.net for o in orders if o.net is not None]
    if len(daily) != len(orders):
        return dict(**base, complete=False)
    fills = [o.trade for o in orders if o.trade]
    fees = math.fsum((t.buy + t.sell) * FEE / 10000 for t in fills)
    gross = math.fsum(t.sell - t.buy for t in fills)
    net = math.fsum(daily)
    if abs(gross - fees - net) > 1e-8:
        raise ValueError("Opening trades do not reconcile")
    peak = total = drawdown = 0.0
    for value in daily:
        total += value
        peak = max(peak, total)
        drawdown = min(drawdown, total - peak)
    return dict(
        **base,
        complete=True,
        trips=len(fills),
        stops=sum(t.stopped for t in fills),
        gross=gross,
        fees=fees,
        net=net,
        daily_percent=fmean(daily) * 100 / CAPITAL,
        at_goal=sum(v >= TARGET for v in daily),
        positive=sum(v > 0 for v in daily),
        idle=len(orders) - len(fills),
        worst=min(daily),
        best=max(daily),
        daily_drawdown=drawdown,
        doubled=net - fees,
        without_best=net - max(daily),
        block_daily=[fmean(daily[i : i + size]) for i in range(0, len(orders), size)],
    )


def _errors(rows: list[OpeningFit]) -> dict[str, Any]:
    total = sum(x.rows for x in rows)
    return dict(
        rows=total,
        common=math.fsum(x.rows * x.common for x in rows) / total,
        graph=math.fsum(x.rows * x.graph for x in rows) / total,
        zero=math.fsum(x.rows * x.zero for x in rows) / total,
    )


def summary(reports: list[PolicyReport]) -> dict[str, Any]:
    """Use the same four planned comparisons even when one cannot be priced."""
    if not reports or reports[0].opening is None:
        raise ValueError("Supply opening reports")
    window = StudyWindow(
        purpose="example" if reports[0].source == "fixture" else "opening",
        blocks=tuple(reports),
    )
    window = StudyWindow.model_validate(window.wire())
    PolicyHistory(windows=(window,))
    ref = reports[0]
    rows = [day for report in window.blocks for day in report.opening or ()]
    n = len(ref.days)
    methods = [aggregate([d.orders[i] for d in rows], n) for i in range(len(METHODS))]
    blocks = {m["method"]: m["block_daily"] for m in methods if m["complete"]}
    blocks["cash"] = [0.0] * len(window.blocks)
    comparisons = []
    for a, b in PAIRS:
        change = None
        if a in blocks and b in blocks:
            values = [x - y for x, y in zip(blocks[a], blocks[b], strict=True)]
            change = asdict(paired(values))
        comparisons.append(dict(method=a, baseline=b, contrast=change))
    return dict(
        source=ref.source,
        days=len(rows),
        methods=methods,
        comparisons=comparisons,
        train=_errors([d.train for d in rows]),
        test=_errors([d.test for d in rows]),
        complete_prices=sum(d.missing == 0 for d in rows),
        max_observed=max(d.observed for d in rows),
        observed_goal=sum(d.observed >= TARGET for d in rows),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if len(args.reports) > 24:
        parser.error("Expected one to 24 panels")
    result = summary(
        [
            PolicyReport.model_validate(decode(read_file(p, 512 << 10), 512 << 10))
            for p in args.reports
        ]
    )
    body = encode(result)
    with args.output.open("xb") as stream:
        stream.write(body)


if __name__ == "__main__":
    main()
