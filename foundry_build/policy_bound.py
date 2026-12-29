"""Aggregate one-share feasibility diagnostics across ordered study panels."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from typing import Any

from signal_foundry.trading.policy_lab.feasibility import ceiling
from signal_foundry.trading.policy_lab.panel import inputs
from signal_foundry.trading.policy_lab.plan import (
    ARRIVALS,
    LAST_DELAY,
    TARGET,
    read_plan,
)


def _summary(values: Sequence[Decimal | None]) -> dict[str, Any]:
    known = [float(v) for v in values if v is not None]
    return dict(
        known=len(known),
        missing=len(values) - len(known),
        at_goal=sum(v >= TARGET for v in known),
        mean_usd=fmean(known) if known else None,
        max_usd=max(known, default=None),
    )


def measure(files: Sequence[Path]) -> dict[str, Any]:
    """Read each pinned study once without reusing overlapping training dates."""
    if not files or len(files) > 64:
        raise ValueError("Supply between one and 64 panels")
    dates: set[str] = set()
    instant = []
    flexible = []
    first = read_plan(files[0])
    for path in files:
        plan = read_plan(path)
        if (plan.symbols, plan.source) != (first.symbols, first.source):
            raise ValueError("Incompatible panels")
        bars, _ = inputs(path.parent, plan)
        for day, market in zip(
            plan.days[-plan.test_days :], bars[-plan.test_days :], strict=True
        ):
            if day in dates:
                raise ValueError("Duplicate date")
            dates.add(day)
            instant.append(ceiling(market[:, :, 0], last_delay=0))
            flexible.append(ceiling(market[:, :, 0], last_delay=LAST_DELAY))
    return dict(
        source=first.source,
        days=len(dates),
        target_usd=TARGET,
        immediate=_summary(instant),
        with_wait=_summary(flexible),
        opportunities=len(dates) * len(first.symbols) * len(ARRIVALS),
    )
