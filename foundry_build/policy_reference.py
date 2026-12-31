"""Summarize verified, disjoint offline evaluations without exporting price paths.

The sampling unit is the entire test block, including sessions spent in cash.
Pair by date before resampling. Inference is exploratory. Adjacent fits reuse
training dates and the small number of blocks limits power.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from statistics import fmean, pstdev
from typing import Any

import numpy as np

from signal_foundry.trading.policy_lab.contracts import (
    EXECUTE,
    Mode,
    PolicyReport,
    Trial,
)
from signal_foundry.trading.policy_lab.plan import CAPITAL, MINUTES, SEED, SLOTS, TARGET

Reports = Sequence[PolicyReport]
FAMILY = 4
BOOTSTRAPS = 10000


def checked(items: Reports) -> None:
    """Refuse mixed designs, incomplete orders and repeated or out-of-order dates."""
    if not 1 <= len(items) <= 64:
        raise ValueError("Expected one to 64 ordered reports")
    reference = items[0]
    last = ""
    for raw in items:
        r = PolicyReport.model_validate(raw.wire())
        if (
            r.symbols != reference.symbols
            or r.build != reference.build
            or r.worker != reference.worker
            or r.backend != reference.backend
            or r.source != reference.source
            or (r.opening is None) != (reference.opening is None)
            or (r.technical is None) != (reference.technical is None)
            or (r.events is None) != (reference.events is None)
            or len(r.days) != len(reference.days)
            or r.days[0] <= last
        ):
            raise ValueError("Mixed designs, repeated dates or disordered reports")
        if any(t.totals is None for t in r.trials):
            raise ValueError("Incomplete methods cannot enter the comparison")
        last = r.days[-1]


@dataclass(frozen=True)
class Contrast:
    difference: float
    lower: float | None
    upper: float | None
    adjusted_p: float | None
    blocks: int


def paired(delta: Sequence[float]) -> Contrast:
    """Two-sided paired sign flips on equal-length block differences.

    Report family-wise Bonferroni p-values. Do not infer from fewer than six
    blocks. Exact enumeration covers up to 16 blocks. Larger panels use a
    seeded Monte Carlo approximation with a plus-one correction. The interval
    describes the observed variability of the unadjusted per-block mean.
    """
    x = np.asarray(delta, dtype=float)
    n = len(delta)
    if not 1 <= n <= 64 or x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError("Unusable block contrasts")
    mean = fmean(delta)
    if n < 6:
        return Contrast(mean, None, None, None, n)
    rng, mc = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    draws = rng.choice(x, (BOOTSTRAPS, n)).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    observed = abs(mean) - 1e-12
    if n <= 16:
        count = sum(
            abs(math.fsum(k * v for k, v in zip(signs, delta, strict=True)) / n)
            >= observed
            for signs in product((-1, 1), repeat=n)
        )
        p = count / (2**n)
    else:
        random = mc.choice([-1.0, 1.0], size=(BOOTSTRAPS, n))
        hits = int((np.abs((random * x).mean(axis=1)) >= observed).sum())
        p = (hits + 1) / (BOOTSTRAPS + 1)
    return Contrast(mean, float(lo), float(hi), min(1.0, p * FAMILY), n)


def contrast(reports: Reports, first: Mode, second: Mode) -> Contrast:
    """Mean daily change in net dollars. Each pair shares a five-day schedule."""
    checked(reports)
    changes = []
    for r in reports:
        totals = {t.method: t.totals for t in r.trials}
        a, b = totals.get(first), totals.get(second)
        if a is None or b is None:
            raise ValueError("Missing contrast")
        changes.append((a.net - b.net) / len(r.days))
    return paired(changes)


def strategy(rows: Sequence[Trial]) -> dict[str, Any]:
    """Pool independently reset balances. Drawdown uses additive net dollars."""
    totals = [r.totals for r in rows if r.totals is not None]
    if len(totals) != len(rows) or not totals:
        raise ValueError("Supply complete results")
    amounts = [v for t in totals for v in t.daily]
    prices = [p for r in rows for p in r.orders]
    gross = math.fsum(t.gross for t in totals)
    fees = math.fsum(t.costs for t in totals)
    count = len(prices)
    names = Counter(p.symbol for p in prices)
    active = sum(len({p.slot // SLOTS for p in r.orders}) for r in rows)
    n = len(amounts)
    net = math.fsum(amounts)
    notionals = math.fsum((t.buy or 0.0) + (t.sell or 0.0) for t in prices)
    peak = 0.0
    level = 0.0
    worst = 0.0
    for v in amounts:
        level += v
        peak = max(level, peak)
        worst = min(worst, level - peak)
    return dict(
        method=rows[0].method,
        days=n,
        trips=count,
        active=active,
        idle=n - active,
        positive=sum(v > 0 for v in amounts),
        at_goal=sum(v >= TARGET for v in amounts),
        best=max(amounts),
        worst=min(amounts),
        gross=gross,
        fees=fees,
        net=net,
        daily_mean=fmean(amounts),
        daily_std=pstdev(amounts),
        daily_percent=fmean(amounts) * 100 / CAPITAL,
        worst_five_percent=fmean(sorted(amounts)[: math.ceil(0.05 * n)]),
        daily_drawdown=worst,
        doubled=net - fees,
        without_best=net - max(amounts),
        net_per_order_pair=net / count if count else None,
        turnover=notionals / (CAPITAL * n),
        held_percent=100 * sum(t.exposed for t in totals) / (n * MINUTES),
        max_weight=max((p.buy or 0.0 for p in prices), default=0.0) / CAPITAL,
        names=len(names),
        largest_trade_share=max(names.values()) / count if count else None,
        break_even_bps=gross * 10000 / notionals if notionals else None,
        average_wait=fmean(p.delay for p in prices) if count else None,
        block_daily=[t.net / len(t.daily) for t in totals],
    )


def _errors(reports: Reports) -> dict[str, Any]:
    examples = [sum(b.examples for b in r.refits) for r in reports]
    rows = sum(r.scores[0].rows for r in reports)
    base = math.fsum(r.zero_mae * r.scores[0].rows for r in reports) / rows
    scores = []
    for parts in zip(*(r.scores for r in reports), strict=True):
        rank_count = sum(s.ranked_slots for s in parts)
        association = math.fsum(
            (s.rank_correlation or 0.0) * s.ranked_slots for s in parts
        )
        scores.append(
            dict(
                method=parts[0].method,
                rows=rows,
                ranked=rank_count,
                rank=association / rank_count if rank_count else None,
                train_mae=math.fsum(
                    n * s.train_mae for n, s in zip(examples, parts, strict=True)
                )
                / sum(examples),
                mae=math.fsum(s.rows * s.mae for s in parts) / rows,
            )
        )
    return dict(zero_mae=base, rows=rows, models=scores)


def summarize(reports: Reports) -> dict[str, Any]:
    """Return no identifiers, raw prices, individual tickets or timestamps."""
    checked(reports)
    methods = [
        strategy(group) for group in zip(*(r.trials for r in reports), strict=True)
    ]
    books = {m["method"]: m for m in methods}
    for row in methods:
        k = row["method"]
        anchor = (
            "immediate"
            if k in EXECUTE
            else "bag" if k in ("bag_q", "bag_ppo") else None
        )
        if anchor:
            row["saving"] = row["net"] - books[anchor]["net"]
    folds = [f for r in reports for f in r.refits]
    return dict(
        source=reports[0].source,
        backend=reports[0].backend,
        days=sum(len(r.days) for r in reports),
        blocks=len(reports),
        refits=len(folds),
        symbols=len(reports[0].symbols),
        ppo_max_kl=max(b.ppo_kl for b in folds),
        ppo_updates=[
            min(b.ppo_updates for b in folds),
            max(b.ppo_updates for b in folds),
        ],
        q_cells=[min(b.q_observed for b in folds), max(b.q_observed for b in folds)],
        errors=_errors(reports),
        strategies=methods,
    )
