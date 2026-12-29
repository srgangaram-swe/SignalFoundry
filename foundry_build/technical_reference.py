"""Audit a frozen indicator experiment. Keep failed books out of rankings.

The four primary comparisons require all blocks on both sides. If either book
fails, the result is unavailable. An additional common-block table describes
what could be priced across every method, without p-values or a promotion claim.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from foundry_build.opening_reference import aggregate
from foundry_build.policy_reference import paired
from signal_foundry.boundary import decode, encode, read_file
from signal_foundry.trading.policy_lab.contracts import PolicyReport
from signal_foundry.trading.policy_lab.history import PolicyHistory, StudyWindow
from signal_foundry.trading.policy_lab.opening_contract import EXIT, LATE, TECH
from signal_foundry.trading.policy_lab.plan import CAPITAL, MINUTES, TARGET
from signal_foundry.trading.policy_lab.technical_contract import (
    TechnicalDay,
    TechnicalFit,
)

PAIRS = (
    ("combined", "cash"),
    ("combined", "price"),
    ("augmented", "price"),
    ("veto", "price"),
)


def _methods(rows: list[TechnicalDay], size: int) -> list[dict[str, Any]]:
    """No provisional P&L on interrupted accounts. Show exposure when estimable."""
    if not rows:
        return []
    result = []
    for i in range(len(TECH)):
        orders = [d.orders[i] for d in rows]
        data = aggregate(orders, size)
        result.append(data)
        if not data["complete"]:
            continue
        trips = [o.trade for o in orders if o.trade]
        daily = [o.net for o in orders if o.net is not None]
        names = Counter(t.symbol for t in trips)
        notional = math.fsum(t.buy + t.sell for t in trips)
        data.update(
            session_std=pstdev(daily),
            worst_five_percent=fmean(sorted(daily)[: math.ceil(len(rows) / 20)]),
            traded_names=len(names),
            largest_share=max(names.values()) / len(trips) if names else None,
            max_weight=max((t.buy for t in trips), default=0.0) / CAPITAL,
            turnover=notional / (CAPITAL * len(rows)),
            held_percent=100 * len(trips) * (EXIT - LATE) / (MINUTES * len(rows)),
            break_even_bps=1e4 * data["gross"] / notional if notional else None,
        )
    return result


def _errors(parts: list[TechnicalFit]) -> dict[str, Any]:
    n = sum(p.rows for p in parts)
    return dict(
        rows=n,
        **{
            name: math.fsum(getattr(p, name) * p.rows for p in parts) / n if n else None
            for name in ("price", "augmented", "blend", "zero")
        },
    )


def _paired(methods: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    blocks = {m["method"]: m["block_daily"] for m in methods if m["complete"]}
    blocks["cash"] = [0.0] * count
    comparisons = []
    for method, baseline in PAIRS:
        change = None
        if method in blocks and baseline in blocks:
            delta = [
                a - b for a, b in zip(blocks[method], blocks[baseline], strict=True)
            ]
            change = asdict(paired(delta))
        comparisons.append(dict(method=method, baseline=baseline, contrast=change))
    return comparisons


def _filter(rows: list[TechnicalDay]) -> dict[str, Any]:
    """Inspect only paired, settled decisions. Report incomplete days explicitly."""
    missed = []
    kept = unknown = idle = 0
    for d in rows:
        base = d.orders[TECH.index("price")]
        veto = d.orders[TECH.index("veto")]
        if base.net is None or veto.net is None:
            unknown += 1
        elif base.trade is None:
            idle += 1
        elif veto.trade is None:
            missed.append(base.net)
        else:
            kept += 1
    return dict(
        blocked=len(missed),
        kept=kept,
        idle=idle,
        unavailable=unknown,
        avoided=-math.fsum(x for x in missed if x < 0),
        forgone=math.fsum(x for x in missed if x > 0),
    )


def summary(reports: list[PolicyReport]) -> dict[str, Any]:
    if not reports or not reports[0].technical:
        raise ValueError("Supply indicator reports")
    ref = reports[0]
    block = StudyWindow(
        purpose="example" if ref.source == "fixture" else "technical",
        blocks=tuple(reports),
    )
    window = StudyWindow.model_validate(block.wire())
    PolicyHistory(windows=(window,))
    sets = [r.technical or () for r in window.blocks]
    rows = [d for group in sets for d in group]
    covered = [
        group
        for group in sets
        if all(o.net is not None for d in group for o in d.orders)
    ]
    all_methods = _methods(rows, len(ref.days))
    signals = [s for d in rows for s in d.signals]
    counts = Counter(sum(s.votes) for s in signals)
    return dict(
        source=ref.source,
        backend=ref.backend,
        days=len(rows),
        blocks=len(sets),
        methods=all_methods,
        comparisons=_paired(all_methods, len(sets)),
        coverage=dict(
            blocks=len(covered),
            excluded=len(sets) - len(covered),
            methods=_methods([d for g in covered for d in g], len(ref.days)),
        ),
        train=_errors([d.train for d in rows]),
        test=_errors([d.test for d in rows if d.test]),
        agreement=dict(
            eligible=len(signals),
            support=[counts[n] for n in range(4)],
            active=sum(s.active for s in signals),
            missing_volume=sum(s.relative is None for s in signals),
            approve=sum(s.passes for s in signals),
        ),
        veto=_filter(rows),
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
