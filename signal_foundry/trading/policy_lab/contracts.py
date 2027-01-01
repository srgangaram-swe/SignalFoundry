"""Compact evidence. Independently replay trades and check paired identities."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, field_validator, model_validator

from signal_foundry.trading.market_time import EASTERN
from signal_foundry.trading.models import Digest, Instant, Limits, Record, Symbol
from signal_foundry.trading.policy_lab.opening_contract import (
    TECH,
    OpeningDay,
    audit_opening,
)
from signal_foundry.trading.policy_lab.plan import (
    ARRIVALS,
    BLOCK,
    FEE,
    HOLD,
    LAST_DELAY,
    SLOTS,
    Backend,
    Day,
    Source,
    validate_days,
)
from signal_foundry.trading.policy_lab.technical_contract import (
    TechnicalDay,
    audit_technical,
)

FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]

Mode = Literal[
    "cash",
    "passive",
    "momentum",
    "boost",
    "robust",
    "forest",
    "bag",
    "counts",
    "tone",
    "bag_q",
    "bag_ppo",
    "immediate",
    "midpoint",
    "q_timing",
    "ppo_timing",
]
CORE: tuple[Mode, ...] = ("boost", "robust", "forest", "bag")
NEWS: tuple[Mode, ...] = ("counts", "tone")
SELECT: tuple[Mode, ...] = ("cash", "passive", "momentum", *CORE, "bag_q", "bag_ppo")
EXECUTE: tuple[Mode, ...] = ("immediate", "midpoint", "q_timing", "ppo_timing")
MAX_SLOTS = 5 * SLOTS


class Fill(Record):
    """A selected parent. Keep a failed observation, never invent its price."""

    slot: StrictInt = Field(ge=0, lt=MAX_SLOTS)
    symbol: Symbol
    delay: StrictInt = Field(ge=0, le=LAST_DELAY)
    buy: FiniteFloat | None = Field(gt=0)
    sell: FiniteFloat | None = Field(gt=0)
    low: FiniteFloat | None = Field(gt=0)
    problem: (
        Literal[
            "missing_entry", "entry_limit", "gap", "exit_limit", "loss_limit", "not_run"
        ]
        | None
    )
    net: FiniteFloat | None


class Totals(Record):
    gross: FiniteFloat
    costs: FiniteFloat = Field(ge=0)
    net: FiniteFloat
    drawdown: FiniteFloat = Field(le=0)
    daily: tuple[FiniteFloat, ...] = Field(min_length=1, max_length=5)
    exposed: StrictInt = Field(ge=0, le=1950)


class Trial(Record):
    method: Mode
    orders: tuple[Fill, ...] = Field(max_length=MAX_SLOTS)
    totals: Totals | None


class Forecast(Record):
    method: Mode
    rows: StrictInt = Field(ge=1, le=MAX_SLOTS * 15)
    mae: FiniteFloat = Field(ge=0)
    train_mae: FiniteFloat = Field(ge=0)
    rank_correlation: FiniteFloat | None = Field(ge=-1, le=1)
    ranked_slots: StrictInt = Field(ge=0, le=MAX_SLOTS)


class PolicyRefit(Record):
    at: Instant
    through: Instant
    examples: StrictInt = Field(ge=1, le=3000)
    episodes: StrictInt = Field(ge=1, le=3000)
    ppo_kl: FiniteFloat = Field(ge=0)
    ppo_updates: StrictInt = Field(ge=0, le=512)
    q_observed: StrictInt = Field(ge=1, le=4096)
    reward_bps: FiniteFloat


def _close(a: float, b: float) -> None:
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("Inconsistent after-cost result")


def _delay(label: Mode, n: int) -> bool:
    if label == "midpoint":
        return n == 2
    return label in {"q_timing", "ppo_timing", "bag_q", "bag_ppo"} or n == 0


def _failed(fill: Fill, prior: float, limits: Limits) -> None:
    """A failed ticket carries only the observations made before stopping."""
    cap = float(limits.maximum_order_notional)
    buy, sell, low = fill.buy, fill.sell, fill.low
    if fill.problem in {"not_run", "missing_entry"}:
        correct = buy is None and sell is None and low is None
    elif fill.problem in {"entry_limit", "gap"}:
        correct = (
            buy is not None
            and (buy > cap) == (fill.problem == "entry_limit")
            and sell is None
            and low is None
        )
    elif (
        buy is None or sell is None or low is None or buy > cap or low > min(buy, sell)
    ):
        correct = False
    elif fill.problem == "exit_limit":
        correct = sell > cap
    else:
        proceeds = min(low, sell * (1 - FEE / 10000)) - buy * (1 + FEE / 10000)
        correct = (
            sell <= cap
            and prior + proceeds <= -float(limits.maximum_session_loss) + 1e-10
        )
    if not correct:
        raise ValueError("Problem code and observed prices disagree")


def _audit_trial(row: Trial, days: int, universe: tuple[str, ...]) -> None:
    limits = Limits()
    slots = tuple(p.slot for p in row.orders)
    if (
        slots != tuple(sorted(set(slots)))
        or (slots and slots[-1] >= days * SLOTS)
        or len(slots) * 2 > limits.max_orders
    ):
        raise ValueError("Invalid parent sequence")
    if row.method in EXECUTE and slots != tuple(range(days * SLOTS)):
        raise ValueError("A fixed execution slot is missing")
    if row.method == "cash" and slots:
        raise ValueError("Cash cannot contain a purchase")
    if row.method == "passive" and (
        slots != tuple(range(0, days * SLOTS, SLOTS))
        or any(p.symbol != universe[0] for p in row.orders)
    ):
        raise ValueError("Invalid fixed stock reference")
    profit = [0.0] * days
    fee = gross = 0.0
    exposed = 0
    broken = False
    for fill in row.orders:
        if fill.symbol not in universe or not _delay(row.method, fill.delay):
            raise ValueError("Unexpected stock or purchase time")
        i = fill.slot // SLOTS
        prior = min(0.0, sum(profit[:i])) + profit[i]
        if fill.problem:
            _failed(fill, prior, limits)
            if broken != (fill.problem == "not_run") or fill.net is not None:
                raise ValueError("No return for an unresolved order")
            broken = True
            continue
        if broken:
            raise ValueError("Unresolved position before a new purchase")
        buy, sell, low = fill.buy, fill.sell, fill.low
        if (
            buy is None
            or sell is None
            or low is None
            or fill.net is None
            or low > min(buy, sell)
            or max(buy, sell) > float(limits.maximum_order_notional)
        ):
            raise ValueError("Incomplete or unexecutable trade")
        cost = (buy + sell) * FEE / 10000
        _close(fill.net, sell - buy - cost)
        if prior + min(low - buy * (1 + FEE / 10000), fill.net) <= -float(
            limits.maximum_session_loss
        ):
            raise ValueError("Loss check was bypassed")
        profit[i] += fill.net
        fee += cost
        gross += sell - buy
        exposed += (350 if row.method == "passive" else HOLD) - fill.delay
    t = row.totals
    if broken != (t is None):
        raise ValueError("Incomplete history cannot be ranked")
    if t is None:
        return
    if exposed != t.exposed:
        raise ValueError("Incorrect exposure")
    _close(t.costs, fee)
    _close(t.gross, gross)
    _close(t.net, gross - fee)
    cumulative = peak = worst = 0.0
    for a, b in zip(t.daily, profit, strict=True):
        _close(a, b)
        cumulative += b
        peak = max(peak, cumulative)
        worst = min(worst, cumulative - peak)
    _close(t.drawdown, worst)


DailyBound = Annotated[FiniteFloat, Field(ge=0, le=SLOTS * 100)]


Version = Annotated[str, Field(pattern=r"^[0-9][A-Za-z0-9.+-]{0,39}$")]


class Toolchain(Record):
    """Actual worker versions plus the implementation and lockfile digest."""

    package: Digest
    python: Version
    numpy: Version
    sklearn: Version
    xgboost: Version | None


class PolicyReport(Record):
    version: Literal["policy-lab-1"] = "policy-lab-1"
    environment: Literal["offline-simulation"] = "offline-simulation"
    order_authorized: Literal[False] = False
    source: Source
    backend: Backend
    seed: Literal[17] = 17
    starting_cash: Literal[500] = 500
    fee_bps: Literal[10] = 10
    plan_digest: Digest
    build: Digest
    worker: Toolchain
    symbols: tuple[Symbol, ...] = Field(min_length=3, max_length=15)
    days: tuple[Day, ...] = Field(min_length=1, max_length=5)
    missing_minutes: StrictInt = Field(ge=0, le=146250)
    opening: tuple[OpeningDay, ...] | None = Field(
        default=None, min_length=1, max_length=5
    )
    technical: tuple[TechnicalDay, ...] | None = Field(
        default=None, min_length=1, max_length=5
    )
    hindsight: tuple[DailyBound | None, ...] = Field(min_length=1, max_length=5)
    events: StrictInt | None = Field(ge=0, le=20000)
    scored: StrictInt | None = Field(ge=0, le=20000)
    zero_mae: FiniteFloat = Field(ge=0)
    refits: tuple[PolicyRefit, ...] = Field(min_length=3, max_length=15)
    scores: tuple[Forecast, ...] = Field(min_length=4, max_length=6)
    trials: tuple[Trial, ...] = Field(min_length=13, max_length=15)

    @field_validator("order_authorized", mode="before")
    @classmethod
    def _no_authority(cls, value: object) -> Literal[False]:
        if value is not False:
            raise ValueError("A research comparison cannot authorize an order")
        return False

    @model_validator(mode="after")
    def verify(self) -> Self:
        validate_days(self.days)
        if (
            len(set(self.symbols)) != len(self.symbols)
            or (self.backend == "xgboost") != (self.worker.xgboost is not None)
            or self.events == 0
            or (self.events is None) != (self.scored is None)
            or (self.scored or 0) > (self.events or 0)
        ):
            raise ValueError("Incomplete study identity")
        if len(self.hindsight) != len(self.days) or (
            self.hindsight.count(None) > self.missing_minutes
        ):
            raise ValueError("Incomplete price coverage for the daily ceilings")
        if self.opening is not None:
            if (
                len(self.opening) != len(self.days)
                or sum(d.missing for d in self.opening) > self.missing_minutes
            ):
                raise ValueError("Missing or misaligned opening outcomes")
            audit_opening(self.opening, self.symbols)
        if self.technical is not None:
            if (
                self.opening is not None
                or len(self.technical) != len(self.days)
                or sum(d.missing for d in self.technical) > self.missing_minutes
            ):
                raise ValueError("Missing or misaligned indicator outcomes")
            audit_opening(self.technical, self.symbols, TECH)
            audit_technical(self.technical, self.symbols)
        n = len(self.days) * SLOTS
        extra = NEWS if self.events is not None else ()
        if (
            tuple(r.method for r in self.scores) != CORE + extra
            or tuple(r.method for r in self.trials) != SELECT + extra + EXECUTE
        ):
            raise ValueError("Missing or reordered comparisons")
        if len(self.refits) * BLOCK != n:
            raise ValueError("Unexpected refit count")
        for i, f in enumerate(self.refits):
            start = datetime.combine(
                date.fromisoformat(self.days[i // 3]), time(9, 30), EASTERN
            )
            when = start + timedelta(minutes=ARRIVALS[i % 3 * BLOCK] - 1)
            bound = (20 * SLOTS + (i % 3) * BLOCK) * len(self.symbols)
            if (
                f.at != when
                or f.through >= when
                or not 1 <= f.episodes <= f.examples <= bound
                or f.ppo_kl > 0.02
                or f.ppo_updates > 48
                or f.q_observed > LAST_DELAY * min(18, f.episodes)
            ):
                raise ValueError(
                    "Invalid refit time, sample counts or policy diagnostics"
                )
        for score in self.scores:
            if (
                score.rows != self.scores[0].rows
                or score.rows > n * len(self.symbols)
                or score.ranked_slots > n
                or score.ranked_slots * 3 > score.rows
                or (score.rank_correlation is None) != (score.ranked_slots == 0)
            ):
                raise ValueError("Unmatched forecast samples")
        index = {
            r.method: tuple((p.symbol, p.slot) for p in r.orders) for r in self.trials
        }
        for row in self.trials:
            _audit_trial(row, len(self.days), self.symbols)
            if row.totals is not None and row.method != "passive":
                for net, limit in zip(row.totals.daily, self.hindsight, strict=True):
                    if limit is not None and net > limit + 1e-8:
                        raise ValueError("Strategy above the one-share bound")
        for group in (EXECUTE, ("bag", "bag_q", "bag_ppo")):
            if any(index[k] != index[group[0]] for k in group):
                raise ValueError("Unmatched execution parents")
            orders = [r.orders for r in self.trials if r.method in group]
            for match in zip(*orders, strict=True):
                _paired(match)
        return self


def _paired(match: tuple[Fill, ...]) -> None:
    """The tail of the same price path cannot have a lower minimum."""
    if len({p.sell for p in match if p.sell is not None}) > 1:
        raise ValueError("Execution policies must share a sale")
    checked = sorted(
        (p for p in match if p.problem != "not_run"), key=lambda p: p.delay
    )
    entries: dict[int, float | None] = {}
    lows: dict[int, float] = {}
    minimum = 0.0
    for p in checked:
        if entries.setdefault(p.delay, p.buy) != p.buy:
            raise ValueError("Different fills for the same purchase")
        if p.low is not None:
            if p.low < minimum or lows.setdefault(p.delay, p.low) != p.low:
                raise ValueError("Incompatible prices on overlapping intervals")
            minimum = p.low
