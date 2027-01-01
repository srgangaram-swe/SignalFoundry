"""Package and compare matched five-day books without releasing price records."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from foundry_build.policy_history import publish
from foundry_build.policy_reference import paired
from signal_foundry.boundary import MAX_EVIDENCE_BYTES, decode, encode, read_file
from signal_foundry.trading.pace.contracts import PaceHistory, PacePanel
from signal_foundry.trading.pace.ledger import Strategy
from signal_foundry.trading.pace.schedule import MAX_TRIPS
from signal_foundry.trading.pace.service import MAX_PANELS
from signal_foundry.trading.policy_lab.plan import CAPITAL, FEE, MINUTES, TARGET

PRIMARY = (
    ("settled.fast", "settled.slow"),
    ("settled.phase", "settled.time"),
    ("settled.phase", "settled.power"),
    ("immediate.fast", "settled.fast"),
)
SCALES = tuple(
    ("settled." + name, "settled.time") for name in ("st16", "st32", "st64", "multi")
)


def totals(books: list[Strategy]) -> dict[str, Any]:
    """Reconcile turnover and cash. Leave an interrupted account without a return."""
    key = books[0].account + "." + books[0].rule
    days = [d for b in books for d in b.sessions]
    orders = [o for d in days for o in d.orders]
    n = len(days)
    daily = [d.net for d in days if d.net is not None]
    result = dict(
        name=key,
        sessions=n,
        covered=len(daily),
        blocked=sum(d.rejected for d in days),
        statuses=dict(Counter(t.status for t in orders)),
        capped=sum(
            sum(o.status == "closed" for d in b.sessions for o in d.orders) == MAX_TRIPS
            for b in books
        ),
    )
    if len(daily) != n:
        return result
    cost = math.fsum(t.buy or 0 for t in orders)
    revenues = math.fsum(t.sell or 0 for t in orders)
    fees = (cost + revenues) * FEE / 10000
    net = math.fsum(daily)
    if abs(revenues - cost - fees - net) > 1e-8:
        raise ValueError("Cash flows do not add up")
    peak = draw = level = 0.0
    for value in daily:
        level += value
        peak = max(level, peak)
        draw = min(draw, level - peak)
    counts = Counter(t.signal.symbol for t in orders)
    width = len(books[0].sessions)
    return dict(
        **result,
        block_means=[fmean(daily[i : i + width]) for i in range(0, n, width)],
        trips=len(orders),
        idle=sum(not d.orders for d in days),
        wins=sum(t.net is not None and t.net > 0 for t in orders),
        positive=sum(v > 0 for v in daily),
        goals=sum(v >= TARGET for v in daily),
        best=max(daily),
        worst=min(daily),
        std=pstdev(daily),
        daily_mean=net / n,
        daily_percent=net / n * 100 / CAPITAL,
        worst_five_percent=fmean(sorted(daily)[: math.ceil(n * 0.05)]),
        sales_5m=sum(t.signal.hold == 5 for t in orders),
        sales_15m=sum(t.signal.hold == 15 for t in orders),
        gross=revenues - cost,
        fees=fees,
        net=net,
        double_cost=net - fees,
        without_best=net - max(daily),
        drawdown=draw,
        total_notional=cost + revenues,
        turnover=(cost + revenues) / (CAPITAL * n),
        exposure_pct=100 * sum(t.signal.hold for t in orders) / (n * MINUTES),
        largest_share=max(counts.values()) / len(orders) if orders else None,
        break_even_bps=(revenues - cost) * 1e4 / (cost + revenues) if orders else None,
    )


def _forecasts(series: PaceHistory) -> list[dict[str, Any]]:
    answer = []
    rows = [d.scores for b in series.blocks for d in b.sessions]
    for group in zip(*rows, strict=True):
        n = sum(d.observations for d in group)
        train = sum(d.examples for d in group)
        ranked = sum(d.ranked for d in group)
        answer.append(
            dict(
                view=group[0].view,
                hold=group[0].hold,
                rows=n,
                train=math.fsum(d.train * d.examples for d in group) / train,
                zero=math.fsum(d.zero * d.observations for d in group) / n,
                test=math.fsum(d.test * d.observations for d in group) / n,
                ranked=ranked,
                rank=(
                    math.fsum((d.rank or 0) * d.ranked for d in group) / ranked
                    if ranked
                    else None
                ),
            )
        )
    return answer


def _contrast(all_books: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    means = {d["name"]: d["block_means"] for d in all_books if "block_means" in d}
    change = None
    if a in means and b in means:
        delta = [x - y for x, y in zip(means[a], means[b], strict=True)]
        change = asdict(paired(delta))
    return dict(first=a, second=b, contrast=change)


def _all(blocks: list[PacePanel]) -> list[dict[str, Any]]:
    if not blocks:
        return []
    return [
        totals(list(group)) for group in zip(*(b.books for b in blocks), strict=True)
    ]


def summarize(history: PaceHistory) -> dict[str, Any]:
    """An absent endpoint is unknown. A diagnostic optimum has no trading authority."""
    verified = PaceHistory.model_validate(history.wire())
    blocks = list(verified.blocks)
    books = _all(blocks)
    intact = [
        b for b in blocks if all(s.net is not None for t in b.books for s in t.sessions)
    ]
    sessions = [d for b in blocks for d in b.sessions]
    return dict(
        source=blocks[0].source,
        backend=blocks[0].backend,
        blocks=len(blocks),
        days=len(sessions),
        eligible=sum(s.available for s in sessions),
        missing=sum(s.missing for s in sessions),
        scores=_forecasts(verified),
        books=books,
        common=dict(blocks=len(intact), books=_all(intact)),
        primary=[_contrast(books, a, b) for a, b in PRIMARY],
        scales=[_contrast(books, a, b) for a, b in SCALES],
        observed=dict(
            full_days=sum(not s.missing for s in sessions),
            scheduled=dict(
                maximum=max(s.scheduled[-1] for s in sessions),
                frictionless=max(s.frictionless for s in sessions),
                full_days_at_goal=sum(
                    not s.missing and s.scheduled[-1] >= TARGET for s in sessions
                ),
                block_budget_mean=fmean(
                    b.scheduled_envelope[-1] / len(b.days) for b in blocks
                ),
                block_best_per_day=max(
                    b.scheduled_envelope[-1] / len(b.days) for b in blocks
                ),
            ),
            block_budget_mean=fmean(b.envelope[-1] / len(b.days) for b in blocks),
            block_best_per_day=max(b.envelope[-1] / len(b.days) for b in blocks),
            blocks_at_mean_goal=sum(
                b.envelope[-1] >= TARGET * len(b.days) for b in blocks
            ),
            limits=[
                dict(
                    trips=k,
                    maximum=max(s.opportunities[k] for s in sessions),
                    mean=fmean(s.opportunities[k] for s in sessions),
                    at_goal=sum(s.opportunities[k] >= TARGET for s in sessions),
                    full_days_at_goal=sum(
                        not s.missing and s.opportunities[k] >= TARGET for s in sessions
                    ),
                )
                for k in (1, 3, 9, 45)
            ],
        ),
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("reports", nargs="+", type=Path)
    args = p.parse_args(argv)
    if len(args.reports) > MAX_PANELS:
        p.error("Supply one to twelve ordered reports")
    items = tuple(
        PacePanel.model_validate(decode(read_file(f), MAX_EVIDENCE_BYTES))
        for f in args.reports
    )
    history = PaceHistory(blocks=items)
    body = encode(summarize(history))
    encode(history.wire())
    path = publish(args.destination, [encode(b.wire()) for b in items], summary=body)
    print(path)


if __name__ == "__main__":
    main()
