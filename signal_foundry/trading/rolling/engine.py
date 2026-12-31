"""Bounded walk-forward comparison. Imported only inside the AlphaForge worker."""

from __future__ import annotations

from decimal import localcontext
from pathlib import Path

import numpy as np

from signal_foundry.boundary import FoundryError, code_identity, package_identity
from signal_foundry.trading.backtest import run as reproduce
from signal_foundry.trading.local_data import load_plan
from signal_foundry.trading.rolling.contracts import (
    EXTENDED,
    Observation,
    Refit,
    RollingReport,
    RollingWork,
)
from signal_foundry.trading.rolling.ensemble import extended
from signal_foundry.trading.rolling.grid import Fold, Sample, aligned, folds
from signal_foundry.trading.rolling.learners import (
    OPTIONAL,
    Extra,
    Training,
    backends,
    bands,
    fit,
)
from signal_foundry.trading.rolling.ledger import Ledger, Market, ledgers, market


def _observation(row: Sample, index: int, lower: float, upper: float) -> Observation:
    x = row.features
    stats = x.relation
    return Observation(
        opened=index,
        reference=x.reference,
        low=row.low,
        high=row.high,
        actual_bps=row.target,
        support=lower,
        resistance=upper,
        previous_low=x.previous_low,
        previous_high=x.previous_high,
        cov_bps2=stats.covariance.tolist(),
        correlation=stats.correlation.tolist(),
        trailing_bps=stats.last.tolist(),
        peer_weights=stats.weights.tolist(),
        peer_move_bps=stats.move,
        pairs=stats.count,
    )


def _apply(
    fold: Fold,
    m: Market,
    extras: tuple[Extra, ...],
    books: list[Ledger],
    observations: list[Observation],
) -> Refit:
    """Freeze a fold before appending any results to the evaluation tape."""
    xs = tuple(r.features for r in fold.test)
    job = Training(fold.training, xs, extras, m.tape.fee_bps)
    simple = fit(job, False)
    enhanced = fit(job, True)
    estimate = bands(job)
    refit = Refit(
        first=len(observations),
        count=len(xs),
        at=xs[0].at,
        trained_through=fold.training[-1].exit_at,
        training_points=len(fold.training),
        neural_loss=(*simple.neural_loss, *enhanced.neural_loss),
        q_change_bps=(simple.policy.last_delta, enhanced.policy.last_delta),
        constant_target=simple.constant,
        support_vectors=estimate.vectors,
    )
    for i, x in enumerate(xs):
        for ledger in books:
            ledger.advance(x, i, m, simple if ledger.features == "own" else enhanced)
        observations.append(
            _observation(
                fold.test[i],
                m.positions[x.at],
                estimate.support[i],
                estimate.resistance[i],
            )
        )
    return refit


def compare(root: Path, work: RollingWork) -> RollingReport:
    """Check the frozen evidence, peer hashes and calendar before any model fit."""
    config = Path(work.config)
    plan = load_plan(config)
    if work.config_identity != plan.identity:
        raise FoundryError("rolling_plan", "Reopen the original minute profile.", 409)
    records = aligned(plan, config.parent, work.selection.symbol)
    tape = reproduce(root, Path(work.state), plan, config.parent, work.selection)
    m = market(tape, records[tape.symbol], plan.threshold_bps)
    versions, extras = backends()
    books = ledgers(m, extras)
    observations: list[Observation] = []
    with (
        localcontext() as ctx,
        np.errstate(divide="raise", over="raise", invalid="raise"),
    ):
        ctx.prec = 28
        try:
            blocks = tuple(
                _apply(f, m, extras, books, observations) for f in folds(plan, records)
            )
            longer = extended(folds(plan, records, EXTENDED), m)
        except (
            ArithmeticError,
            np.linalg.LinAlgError,
            ValueError,
            RuntimeError,
        ) as exc:
            raise FoundryError(
                "rolling_fit",
                "A model could not fit this study. Check the ML environment and data.",
                409,
            ) from exc
        runs = tuple(b.report(m) for b in books)
    one, two = tuple(records)[1:]
    return RollingReport(
        version="rolling-2",
        worker=package_identity(root, "alphaforge"),
        symbol=tape.symbol,
        peers=(one, two),
        artifact=tape.artifact,
        build=code_identity(root),
        backends=versions,
        unavailable=tuple(x for x in OPTIONAL if x not in extras),
        starting_equity=tape.starting_equity,
        fee_bps=tape.fee_bps,
        hurdle_bps=tape.hurdle_bps,
        times=tape.times,
        prices=tape.prices,
        dates=tape.dates,
        blocks=blocks,
        points=tuple(observations),
        experiments=runs,
        longer=longer,
    )
