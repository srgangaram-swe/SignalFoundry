"""Walk-forward historical research, isolated in the numerical worker.

For a block of three decision times we fit once, using only fully settled
labels. Model inference is row-wise. No eligible stock is removed on the
basis of its eventual fill or return. Repricing happens after selection.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from signal_foundry.boundary import FoundryError, code_identity, package_identity
from signal_foundry.trading.policy_lab.boost import Forecasts, predict
from signal_foundry.trading.policy_lab.contracts import (
    CORE,
    EXECUTE,
    NEWS,
    SELECT,
    Forecast,
    Mode,
    PolicyRefit,
    PolicyReport,
    Toolchain,
)
from signal_foundry.trading.policy_lab.execution import Timing, fit_timing
from signal_foundry.trading.policy_lab.feasibility import ceiling
from signal_foundry.trading.policy_lab.features import Grid, grid, ranks
from signal_foundry.trading.policy_lab.ledger import ZERO, Book
from signal_foundry.trading.policy_lab.opening import evaluate_openings
from signal_foundry.trading.policy_lab.panel import Array, Event, inputs
from signal_foundry.trading.policy_lab.plan import (
    BLOCK,
    HOLD,
    HURDLE,
    LAST_DELAY,
    SEED,
    SLOTS,
    Plan,
    Work,
    read_plan,
)
from signal_foundry.trading.policy_lab.technical import evaluate_technical

SETTLED = timedelta(minutes=1 + HOLD)
TRAIN_DAYS = 20


@dataclass(frozen=True)
class Fold:
    predictions: Forecasts
    timing: Timing
    receipt: PolicyRefit


def fit(g: Grid, start: int, plan: Plan) -> Fold:
    """At most 20 prior sessions plus already settled rows today.

    Distinct calendar seeds make the results invariant to the order or
    presence of other panels. The entire cross-section crosses a split
    together. Missing labels affect the training set, never test eligibility.
    """
    when = g.times[start]
    begin = max(0, start // SLOTS - TRAIN_DAYS) * SLOTS
    end = start
    while end > begin and g.times[end - 1] + SETTLED >= when:
        end -= 1
    train = slice(begin, end)
    test = slice(start, start + BLOCK)
    good = np.isfinite(g.features[train]).all(2) & np.isfinite(g.returns[train])
    known = np.isfinite(g.features[test]).all(2)
    row_ids, _ = np.nonzero(good)
    if len(row_ids) < 32 or not known.any(axis=1).all():
        raise ValueError("Insufficient historical coverage")
    seed, actor_seed = np.random.SeedSequence(
        [SEED, when.toordinal(), when.hour * 60 + when.minute]
    ).generate_state(2)
    usable = good & np.isfinite(g.timing[train]).all((2, 3))
    timing = fit_timing(
        g.timing[train][usable], g.costs[train][usable], int(actor_seed)
    )
    events = None
    if plan.event_digest:
        events = g.events[train][good], g.events[test][known]
    predictions = predict(
        plan.backend,
        g.features[train][good],
        g.returns[train][good],
        (row_ids // SLOTS).astype(float),
        g.features[test][known],
        events,
        int(seed),
    )
    table: dict[Mode, Array] = {}
    for method, values in predictions.test.items():
        table[method] = np.full(known.shape, np.nan)
        table[method][known] = values
    receipt = PolicyRefit(
        at=when,
        through=g.times[begin + int(row_ids[-1])] + SETTLED,
        examples=len(row_ids),
        episodes=timing.episodes,
        ppo_kl=timing.actor.max_kl,
        ppo_updates=timing.actor.updates,
        q_observed=timing.observed,
        reward_bps=timing.actor.reward,
    )
    return Fold(Forecasts(table, predictions.residuals), timing, receipt)


@dataclass
class Accuracy:
    """Count valid paired targets, not per-day averages of unequal samples."""

    error: float = 0.0
    absolute: float = 0.0
    rows: int = 0
    training: float = 0.0
    examples: int = 0
    correlations: list[float] = field(default_factory=list)

    def score(self, estimates: Array, outcomes: Array) -> None:
        paired = np.isfinite(estimates) & np.isfinite(outcomes)
        forecast = estimates[paired]
        observed = outcomes[paired]
        self.error += float(np.abs(forecast - observed).sum())
        self.absolute += float(np.abs(observed).sum())
        self.rows += len(observed)
        if len(observed) >= 3 and np.ptp(forecast) > 0 and np.ptp(observed) > 0:
            rho = np.corrcoef(ranks(forecast), ranks(observed))[0, 1]
            self.correlations.append(float(np.clip(rho, -1, 1)))

    def summary(self, method: Mode) -> Forecast:
        if not self.rows:
            raise ValueError("No realized forecast outcomes")
        return Forecast(
            method=method,
            rows=self.rows,
            mae=self.error / self.rows,
            train_mae=self.training / self.examples,
            rank_correlation=(
                float(np.mean(self.correlations)) if self.correlations else None
            ),
            ranked_slots=len(self.correlations),
        )


def select(estimate: Array, prior: Array, *, momentum: bool = False) -> int | None:
    """Fixed share size. Break equal scores in frozen symbol order."""
    excess = estimate - HURDLE
    scores = excess if momentum else excess * prior
    index = int(np.argmax(np.where(np.isfinite(scores), scores, -np.inf)))
    return index if scores[index] > 0 else None


@dataclass(frozen=True)
class Market:
    plan: Plan
    bars: Array
    g: Grid
    offset: int

    def trade(self, books: dict[Mode, Book], fold: Fold, slot: int) -> None:
        """One independent book per method. Timing can never change a parent."""
        row = self.offset + slot
        day = self.bars[row // SLOTS]
        symbols = self.plan.symbols
        features = self.g.features[row]
        prior = self.g.reference[row]
        fixed = int(np.flatnonzero(np.isfinite(features).all(1))[0])
        q, ppo = fold.timing.delays(self.g.timing[row, fixed])
        for method, delay in zip(EXECUTE, (0, 2, q, ppo), strict=True):
            books[method].place(slot, symbols[fixed], day[fixed], delay)
        if slot % SLOTS == 0:
            books["passive"].place(slot, symbols[0], day[0], 0)
        stock = select(features[:, 0], prior, momentum=True)
        if stock is not None:
            books["momentum"].place(slot, symbols[stock], day[stock], 0)
        for method, values in fold.predictions.test.items():
            stock = select(values[slot % BLOCK], prior)
            if stock is None:
                continue
            books[method].place(slot, symbols[stock], day[stock], 0)
            if method == "bag":
                q, ppo = fold.timing.delays(self.g.timing[row, stock])
                books["bag_q"].place(slot, symbols[stock], day[stock], q)
                books["bag_ppo"].place(slot, symbols[stock], day[stock], ppo)


def _toolchain(root: Path, plan: Plan) -> Toolchain:
    try:
        return Toolchain(
            package=package_identity(root, "alphaforge"),
            python=platform.python_version(),
            numpy=np.__version__,
            sklearn=version("scikit-learn"),
            xgboost=version("xgboost") if plan.backend == "xgboost" else None,
        )
    except PackageNotFoundError as exc:
        raise FoundryError(
            "policy_backend", "Install the selected worker dependencies.", 503
        ) from exc


def evaluate(
    build: str, plan: Plan, bars: Array, events: tuple[Event, ...], worker: Toolchain
) -> PolicyReport:
    """Fixed number of independent fits and order books. Retain one fold at a time."""
    offset = (len(plan.days) - plan.test_days) * SLOTS
    g = grid(plan, bars, events)
    market = Market(plan, bars, g, offset)
    extra = NEWS if plan.event_digest else ()
    books = {k: Book(k, [ZERO] * plan.test_days) for k in SELECT + extra + EXECUTE}
    metrics = {k: Accuracy() for k in CORE + extra}
    refits = []
    for start in range(offset, len(g.times), BLOCK):
        fold = fit(g, start, plan)
        refits.append(fold.receipt)
        for j in range(BLOCK):
            market.trade(books, fold, start - offset + j)
        for k, metric in metrics.items():
            metric.training += fold.predictions.residuals[k]
            metric.examples += fold.receipt.examples
            for j, estimates in enumerate(fold.predictions.test[k]):
                metric.score(estimates, g.returns[start + j])
    scores = tuple(v.summary(k) for k, v in metrics.items())
    # This ex-post bound never enters a fit, forecast, order or ranking.
    limits = tuple(
        ceiling(day[:, :, 0], last_delay=LAST_DELAY) for day in bars[-plan.test_days :]
    )
    return PolicyReport(
        technical=(
            evaluate_technical(plan, bars)
            if plan.version == "selection-technical-1"
            else None
        ),
        opening=(
            evaluate_openings(plan, bars)
            if plan.version == "selection-opening-1"
            else None
        ),
        hindsight=tuple(None if v is None else float(v) for v in limits),
        source=plan.source,
        backend=plan.backend,
        plan_digest=plan.identity,
        build=build,
        worker=worker,
        symbols=plan.symbols,
        days=plan.days[-plan.test_days :],
        missing_minutes=int(np.isnan(bars[..., 0]).sum()),
        events=len(events) if extra else None,
        scored=sum(e.tone is not None for e in events) if extra else None,
        zero_mae=metrics["bag"].absolute / metrics["bag"].rows,
        scores=scores,
        refits=tuple(refits),
        trials=tuple(b.report() for b in books.values()),
    )


def compare(root: Path, work: Work) -> PolicyReport:
    """Run solely against the plan pinned by the operator on startup."""
    path = Path(work.location)
    plan = read_plan(path)
    if plan.identity != work.plan_digest:
        raise FoundryError("policy_changed", "The study plan changed. Reload it.", 409)
    build = code_identity(root)
    bars, events = inputs(path.parent, plan)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return evaluate(build, plan, bars, events, _toolchain(root, plan))
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise FoundryError(
            "policy_study", "The requested historical comparison is incomplete.", 422
        ) from exc
