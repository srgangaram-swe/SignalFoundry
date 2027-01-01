"""Freeze conditional picks without access to future open prices."""

from __future__ import annotations

from typing import cast

import numpy as np

from signal_foundry.trading.pace.features import Rows
from signal_foundry.trading.pace.ledger import Signal
from signal_foundry.trading.pace.models import Model
from signal_foundry.trading.pace.schedule import (
    COARSE,
    DIPS,
    FIRST,
    RANK,
    RULES,
    STRIDE,
    Rule,
    View,
)
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import HURDLE


def _choice(
    rule: Rule, rows: Rows, pred: dict[View, Array], segment: slice
) -> tuple[int, int, float | None] | None:
    """Prefer the earlier stock in the input and then the five-minute horizon."""
    drop = rows.drop[segment]
    confirm = rows.bounce[segment]
    if rule in DIPS:
        dip = np.where(confirm, drop, np.inf) if rule == "bounce" else drop
        j = int(np.argmin(dip))
        return (segment.start + j, 0, None) if dip[j] < 0 else None
    name = (
        "phase"
        if rule in ("coarse", "screened", "rank_phase")
        else "time" if rule == "rank_time" else rule
    )
    estimates = pred[cast(View, name)][segment]
    scores = (estimates - HURDLE) * rows.close[segment, None]
    if rule == "screened":
        scores[~confirm] = -np.inf
    i, k = divmod(int(np.argmax(scores)), 2)
    if rule not in RANK and scores[i, k] <= 0:
        return None
    return segment.start + i, k, float(estimates[i, k])


def opportunities(
    rows: Rows, models: tuple[Model, ...], names: tuple[str, ...]
) -> dict[Rule, list[Signal]]:
    """Decisions indexed by minute. The two cash policies see identical quotes."""
    plans: dict[Rule, list[Signal]] = {rule: [] for rule in RULES}
    pred = {m.view: m.forecasts for m in models}
    boundaries = [0, *(np.flatnonzero(np.diff(rows.minute)) + 1).tolist(), len(rows)]
    for begin, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        t = int(rows.minute[begin])
        for rule in RULES:
            if rule == "cash" or (rule in COARSE and (t - FIRST) % STRIDE):
                continue
            choice = _choice(rule, rows, pred, slice(begin, end))
            if choice is None:
                continue
            j, k, prediction = choice
            plans[rule].append(
                Signal(
                    symbol=names[rows.stock[j]],
                    minute=t,
                    hold=5 if k == 0 else 15,
                    close=float(rows.close[j]),
                    dip=float(rows.drop[j]),
                    bounce=bool(rows.bounce[j]),
                    prediction=prediction,
                )
            )
    return plans
