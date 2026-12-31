"""Fit with the locked tree worker, freeze decisions, then reveal later outcomes."""

from __future__ import annotations

from collections import deque
from itertools import product
from pathlib import Path

import numpy as np

from signal_foundry.boundary import FoundryError, code_identity
from signal_foundry.trading.pace.ceiling import best_curve, block_curve, scheduled_curve
from signal_foundry.trading.pace.contracts import PacePanel
from signal_foundry.trading.pace.decisions import opportunities
from signal_foundry.trading.pace.features import labels, observe
from signal_foundry.trading.pace.ledger import Cash, SessionBook, Strategy
from signal_foundry.trading.pace.models import fit, historical, score
from signal_foundry.trading.pace.schedule import (
    ACCOUNTS,
    LOOKBACK,
    RULES,
    Account,
    Rule,
)
from signal_foundry.trading.pace.scores import Session
from signal_foundry.trading.pace.simulate import session
from signal_foundry.trading.policy_lab.contracts import Toolchain
from signal_foundry.trading.policy_lab.engine import _toolchain
from signal_foundry.trading.policy_lab.panel import Array, inputs
from signal_foundry.trading.policy_lab.plan import MINUTES, Plan, Work, read_plan


def evaluate(build: str, plan: Plan, bars: Array, worker: Toolchain) -> PacePanel:
    """One rolling daily fit and two funding policies on each identical pick list."""
    if (
        len(plan.days) != plan.test_days + LOOKBACK
        or plan.event_digest
        or bars.shape != (len(plan.days), len(plan.symbols), MINUTES, 5)
    ):
        raise ValueError("Pace needs 20 prior price-only days")
    prior = deque(
        (historical(plan.days[i], bars[i]) for i in range(LOOKBACK)), maxlen=LOOKBACK
    )
    accounts = {(a, r): Cash(a) for a, r in product(ACCOUNTS, RULES)}
    tapes: dict[tuple[Account, Rule], list[SessionBook]] = {key: [] for key in accounts}
    sessions = []
    for i in range(LOOKBACK, len(bars)):
        day = bars[i]
        stamp = plan.days[i]
        rows = observe(day)
        trained = tuple(fit(plan.backend, list(prior), stamp, rows))
        candidates = opportunities(rows, trained, plan.symbols)
        for key, cash in accounts.items():
            tapes[key].append(session(cash, candidates[key[1]], plan.symbols, day))
        # Retrospective outcomes are inaccessible to the decision functions.
        sessions.append(
            Session(
                available=len(rows),
                missing=int(np.isnan(day[:, :, 0]).sum()),
                opportunities=best_curve(day[:, :, 0]),
                scheduled=scheduled_curve(day),
                frictionless=scheduled_curve(day, fee_bps=0)[-1],
                scores=score(rows, labels(day, rows), trained),
            )
        )
        if i + 1 < len(bars):
            prior.append(historical(stamp, day))
    return PacePanel(
        version="pace-2",
        environment="offline-simulation",
        order_authorized=False,
        source=plan.source,
        backend=plan.backend,
        worker=worker,
        build=build,
        plan_digest=plan.identity,
        symbols=plan.symbols,
        days=plan.days[-plan.test_days :],
        sessions=tuple(sessions),
        envelope=block_curve(tuple(s.opportunities for s in sessions)),
        scheduled_envelope=block_curve(tuple(s.scheduled for s in sessions)),
        books=tuple(
            Strategy(rule=r, account=a, sessions=tuple(t))
            for (a, r), t in tapes.items()
        ),
    )


def compare(root: Path, job: Work) -> PacePanel:
    path = Path(job.location)
    plan = read_plan(path)
    if plan.identity != job.plan_digest:
        raise FoundryError("pace_changed", "The price panel changed. Reload it.", 409)
    data, _ = inputs(path.parent, plan)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return evaluate(code_identity(root), plan, data, _toolchain(root, plan))
    except (ArithmeticError, ValueError, RuntimeError) as cause:
        raise FoundryError(
            "pace_input", "This price comparison could not be verified.", 422
        ) from cause
