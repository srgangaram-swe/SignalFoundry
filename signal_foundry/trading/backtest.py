"""Replay the trained forecast and both frozen rules on exactly the same bars.

The API accepts one symbol and a saved artifact identity. It has no parameter
search, holdout override, broker client, account state, URL or filesystem input.
Two research alternatives use only earlier data. All five books pay identical
fees and have independent, equal budgets.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Literal

from pydantic import Field, FiniteFloat

from signal_foundry.boundary import FoundryError, code_identity
from signal_foundry.trading.forecast import (
    HOLD,
    LAG,
    STEP,
    Fit,
    hurdle,
    study_symbol,
    windows,
)
from signal_foundry.trading.local_data import LocalPlan, local_bars
from signal_foundry.trading.market_time import MINUTE, Session
from signal_foundry.trading.models import (
    Bar,
    Digest,
    Instant,
    Limits,
    PaperConfig,
    Record,
    StudyPlan,
    Symbol,
)
from signal_foundry.trading.rehearsal import (
    ExecutionBook,
    RoundTrip,
    RuleResult,
    replay,
)
from signal_foundry.trading.selection import Calibration, calibrate, challengers
from signal_foundry.trading.session_returns import DateMark, SessionReturn, daily, dates
from signal_foundry.trading.store import Journal
from signal_foundry.trading.study import Artifact, paper_bars, require_study

Model = Literal[
    "ridge", "momentum", "mean_reversion", "selective_momentum", "selective_reversion"
]
ZERO = Decimal(0)


class BacktestRequest(Record):
    symbol: Symbol
    artifact: Digest


class Deal(Record):
    opened: int = Field(ge=0, lt=20000)
    closed: int = Field(ge=1, lt=20000)
    gross: FiniteFloat
    fee: FiniteFloat = Field(ge=0)
    net: FiniteFloat
    cumulative: FiniteFloat


class MarkedPath(Record):
    """One reconciled price path. Never re-use result identities as order inputs."""

    decisions: int = Field(ge=0, le=20000)
    size_blocks: int = Field(ge=0, le=20000)
    budget_blocks: int = Field(ge=0, le=20000)
    deals: tuple[Deal, ...] = Field(max_length=500)
    values: tuple[FiniteFloat, ...] = Field(min_length=1, max_length=20000)
    costs: FiniteFloat = Field(ge=0)
    drawdown: FiniteFloat = Field(le=0)
    daily: tuple[SessionReturn, ...] = Field(min_length=1, max_length=366)


class Run(MarkedPath):
    model: Model


class Tape(Record):
    environment: Literal["historical-backtest"] = "historical-backtest"
    live_authorized: Literal[False] = False
    artifact: Digest
    model_identity: Digest
    symbol: Symbol
    fee_bps: int = Field(ge=1, le=100)
    quantity: int = Field(ge=1, le=100000000)
    window: int = Field(ge=2, le=120)
    hurdle_bps: FiniteFloat
    sessions: int = Field(ge=1, le=366)
    times: tuple[Instant, ...] = Field(min_length=1, max_length=20000)
    prices: tuple[FiniteFloat, ...] = Field(min_length=1, max_length=20000)
    calibration: Calibration
    starting_equity: FiniteFloat = Field(gt=0)
    target_pct: Literal[5] = 5
    dates: tuple[DateMark, ...] = Field(min_length=1, max_length=366)
    runs: tuple[Run, ...] = Field(min_length=5, max_length=5)
    passive_net: FiniteFloat | None


def _ridge(
    fit: Fit,
    plan: StudyPlan,
    days: tuple[Session, ...],
    bars: dict[datetime, Bar],
    limits: Limits,
    fee: Decimal,
) -> ExecutionBook:
    """Fixed forecast, one minute for processing, five held minutes, no overlap."""
    book = ExecutionBook(limits, fee)
    for day in days:
        grid = windows(day, bars, plan.window)
        anchor = book.net
        if grid.missing:
            raise FoundryError(
                "backtest_gap", "The forecast has missing test windows.", 409
            )
        for row in grid.samples:
            book.decisions += 1
            if fit.predict(row.x) <= hurdle(plan):
                continue
            first = row.at + LAG * MINUTE
            book.fill(bars[first], False)
            if book.entry is None:
                continue
            for i in range(HOLD + 1):
                book.mark(bars[first + i * MINUTE].open, anchor)
                if book.halted:
                    raise FoundryError(
                        "backtest_halt", "A forecast exceeded its loss limit.", 409
                    )
            book.fill(bars[row.at + STEP * MINUTE], False)
            book.mark(row.exit, anchor)
            if book.halted or book.entry is not None:
                raise FoundryError(
                    "backtest_halt", "The forecast could not exit safely.", 409
                )
    return book


def _run(
    model: Model,
    trades: tuple[RoundTrip, ...],
    times: dict[datetime, int],
    prices: tuple[Decimal, ...],
    limits: Limits,
    fee: Decimal,
    decisions: int,
    size: int,
    budget: int,
    frames: tuple[DateMark, ...],
) -> Run:
    marked = mark_path(
        trades, times, prices, limits, fee, decisions, size, budget, frames
    )
    return Run(model=model, **marked.model_dump())


def mark_path(
    trades: tuple[RoundTrip, ...],
    times: dict[datetime, int],
    prices: tuple[Decimal, ...],
    limits: Limits,
    fee: Decimal,
    decisions: int,
    size: int,
    budget: int,
    frames: tuple[DateMark, ...],
) -> MarkedPath:
    """Mark every minute with entry cost accrued. Charge exit cost only on exit."""
    qty = limits.quantity
    net = costs = peak = drawdown = ZERO
    values: list[float] = []
    deals: list[Deal] = []
    for trade in trades:
        start, end = times[trade.entry], times[trade.exit]
        if not len(values) <= start < end:
            raise FoundryError("backtest_overlap", "Overlapping or reversed fills.")
        values.extend([float(net)] * (start - len(values)))
        price = prices[start]
        for index in range(start, end):
            mark = net + qty * (prices[index] - price - price * fee)
            values.append(float(mark))
            peak = max(peak, mark)
            drawdown = min(drawdown, mark - peak)
        gross = qty * (prices[end] - price)
        cost = qty * (prices[end] + price) * fee
        if (float(gross), float(cost), float(gross - cost)) != (
            trade.gross,
            trade.cost,
            trade.net,
        ):
            raise FoundryError(
                "backtest_divergence", "Fill accounting could not be reproduced."
            )
        costs += cost
        net += gross - cost
        peak = max(peak, net)
        drawdown = min(drawdown, net - peak)
        deals.append(
            Deal(
                opened=start,
                closed=end,
                gross=float(gross),
                fee=float(cost),
                net=float(gross - cost),
                cumulative=float(net),
            )
        )
    values.extend([float(net)] * (len(prices) - len(values)))
    return MarkedPath(
        deals=tuple(deals),
        values=tuple(values),
        costs=float(costs),
        decisions=decisions,
        size_blocks=size,
        budget_blocks=budget,
        drawdown=float(drawdown),
        daily=daily(frames, trades, times, prices, limits, fee, values),
    )


def _compare(
    study: Artifact, symbol: str, bars: tuple[Bar, ...], identity: str
) -> Tape:
    """Linear marking after reproducing the frozen study. No broker work."""
    plan = study.plan
    selected = study.instruments[plan.symbols.index(symbol)]
    verified = study_symbol(symbol, identity, bars, study.sessions, plan)
    if verified != selected:
        raise FoundryError(
            "backtest_divergence", "Saved model or forecast results changed."
        )
    limits = study.rehearsal.limits
    rules = replay(symbol, bars, study.sessions, plan, limits)
    if rules != tuple(row for row in study.rehearsal.results if row.symbol == symbol):
        raise FoundryError("backtest_divergence", "Saved rule results changed.")
    days = tuple(s for s in study.sessions if s.opening >= plan.selection_end)
    valid = {b.at: b for b in bars if b.at >= plan.selection_end and b.volume > 0}
    expected = sum((s.closing - s.opening) // MINUTE for s in days)
    if len(valid) != expected or any(
        r.missing or r.halted or r.open_since for r in rules
    ):
        raise FoundryError(
            "backtest_gap",
            "Comparison needs complete sessions and flat exits. Check the study.",
            409,
        )
    prices = tuple(b.open for b in valid.values())
    times = {t: i for i, t in enumerate(valid)}
    fee = Decimal(plan.cost_bps_per_side) / 10000
    frames = dates(days, times, prices, limits, fee, plan.window)
    calibration = calibrate(plan, study.sessions, bars, limits, fee)
    original = _ridge(verified.model, plan, days, valid, limits, fee)
    alternatives = challengers(plan, days, valid, limits, fee, calibration)

    def marked(name: Model, record: ExecutionBook | RuleResult) -> Run:
        return _run(
            name,
            tuple(record.trades),
            times,
            prices,
            limits,
            fee,
            record.decisions,
            record.size_blocks,
            record.budget_blocks,
            frames,
        )

    runs = [marked("ridge", original)]
    runs.extend(marked(r.rule, r) for r in rules)
    runs.extend(marked(name, book) for name, book in alternatives.items())
    return Tape(
        artifact=study.identity,
        model_identity=verified.model.identity,
        symbol=symbol,
        fee_bps=plan.cost_bps_per_side,
        quantity=int(limits.quantity),
        window=plan.window,
        hurdle_bps=hurdle(plan),
        sessions=len(days),
        calibration=calibration,
        starting_equity=float(limits.maximum_position_notional),
        dates=frames,
        times=tuple(valid),
        prices=tuple(map(float, prices)),
        runs=tuple(runs),
        passive_net=rules[0].passive_net,
    )


def run(
    root: Path,
    state: Path,
    config: PaperConfig | LocalPlan,
    directory: Path,
    request: BacktestRequest,
) -> Tape:
    """Recheck original input digests, exact model and rule decisions before display."""
    with (
        closing(Journal(state)) as journal,
        journal.exclusive(),
        localcontext() as money,
    ):
        study = require_study(root, journal, config)
        if (
            study.identity != request.artifact
            or request.symbol not in study.plan.symbols
        ):
            raise FoundryError(
                "backtest_identity", "Refresh the study and choose a saved symbol.", 409
            )
        identity, bars = (
            paper_bars(journal, config, request.symbol)
            if isinstance(config, PaperConfig)
            else local_bars(directory, config, request.symbol)
        )
        # Original training and rule functions have the same Decimal context.
        money.prec = 28
        result = _compare(study, request.symbol, bars, identity)
        if study.code_identity != code_identity(root):
            raise FoundryError(
                "backtest_identity", "Source changed during replay.", 409
            )
        return result
