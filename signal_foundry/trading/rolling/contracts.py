"""Bounded observations, forecasts and decisions on one shared clock."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, FiniteFloat, model_validator

from signal_foundry.trading.backtest import BacktestRequest, MarkedPath
from signal_foundry.trading.models import Digest, Instant, Record, Symbol
from signal_foundry.trading.rolling.audit import reconcile
from signal_foundry.trading.session_returns import DateMark

ModelName = Literal[
    "momentum", "neural", "histogram", "q_learning", "xgboost", "catboost"
]
FeatureSet = Literal["own", "peers"]
Level = Annotated[FiniteFloat, Field(gt=0)]
Vector = Annotated[tuple[FiniteFloat, ...], Field(min_length=3, max_length=3)]
Matrix = Annotated[tuple[Vector, ...], Field(min_length=3, max_length=3)]
MAX_BARS = 2340
MAX_POINTS = 432
HORIZON = 5
HISTORY = 216
CALIBRATION = 48
CADENCE = 120
EXTENDED = 30
EXTENDED_HISTORY = 432


class RollingWork(Record):
    """Only the trusted service can supply paths. Browser selection has two fields."""

    state: str = Field(min_length=1, max_length=2048)
    config: str = Field(min_length=1, max_length=2048)
    config_identity: Digest
    selection: BacktestRequest


class Refit(Record):
    first: int = Field(ge=0, lt=MAX_POINTS)
    count: int = Field(ge=1, le=CADENCE // HORIZON)
    at: Instant
    trained_through: Instant
    training_points: int = Field(ge=96, le=HISTORY)
    neural_loss: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
    q_change_bps: tuple[FiniteFloat, FiniteFloat]
    constant_target: bool
    support_vectors: int = Field(ge=0, le=HISTORY - CALIBRATION)


class Observation(Record):
    opened: int = Field(ge=0, lt=MAX_BARS)
    reference: Level
    low: Level
    high: Level
    actual_bps: FiniteFloat
    support: Level
    resistance: Level
    previous_low: Level
    previous_high: Level
    cov_bps2: Matrix
    correlation: Matrix
    trailing_bps: Vector
    peer_weights: tuple[FiniteFloat, FiniteFloat]
    peer_move_bps: FiniteFloat
    pairs: int = Field(ge=2, le=120)

    @model_validator(mode="after")
    def aligned(self) -> Self:
        if not (
            self.low <= self.high
            and self.support <= self.resistance
            and self.previous_low <= self.previous_high
        ):
            raise ValueError("Inverted market range")
        for i in range(3):
            if self.cov_bps2[i][i] < 0:
                raise ValueError("Negative variance")
            for j in range(3):
                if (
                    abs(self.correlation[i][j]) > 1
                    or self.correlation[i][j] != self.correlation[j][i]
                    or self.cov_bps2[i][j] != self.cov_bps2[j][i]
                ):
                    raise ValueError("Invalid pair statistic")
        return self


class Experiment(Record):
    model: ModelName
    features: FeatureSet
    forecasts_bps: tuple[FiniteFloat, ...] | None = Field(max_length=MAX_POINTS)
    training_mae_bps: tuple[FiniteFloat, ...] | None = Field(max_length=18)
    long_targets: tuple[bool, ...] = Field(min_length=1, max_length=MAX_POINTS)
    path: MarkedPath


class EnsembleRefit(Record):
    first: int = Field(ge=0, lt=MAX_POINTS)
    count: int = Field(ge=1, le=CADENCE // HORIZON)
    at: Instant
    trained_through: Instant
    training_points: int = Field(ge=96, le=EXTENDED_HISTORY)
    own_training_mae: FiniteFloat
    peer_training_mae: FiniteFloat


class EnsemblePoint(Record):
    """Fixed order in each prediction vector is Ridge, forest, boosting."""

    opened: int = Field(ge=0, lt=MAX_BARS)
    actual_bps: FiniteFloat
    own: Vector
    peers: Vector


class DecisionRule(Record):
    features: FeatureSet
    exit_rule: Literal["recheck", "band"]
    path: MarkedPath


class ThirtyMinutes(Record):
    blocks: tuple[EnsembleRefit, ...] = Field(min_length=1, max_length=18)
    points: tuple[EnsemblePoint, ...] = Field(min_length=1, max_length=MAX_POINTS)
    policies: tuple[DecisionRule, ...] = Field(min_length=4, max_length=4)


class RollingReport(Record):
    environment: Literal["offline-walk-forward"] = "offline-walk-forward"
    live_authorized: Literal[False] = False
    version: Literal["rolling-1", "rolling-2"]
    worker: Digest | None = None
    seed: Literal[42] = 42
    symbol: Symbol
    peers: tuple[Symbol, Symbol]
    artifact: Digest
    build: Digest
    backends: tuple[str, ...] = Field(min_length=2, max_length=4)
    unavailable: tuple[Literal["xgboost", "catboost"], ...] = Field(max_length=2)
    starting_equity: Level
    fee_bps: int = Field(ge=1, le=100)
    hurdle_bps: Level
    times: tuple[Instant, ...] = Field(min_length=1, max_length=MAX_BARS)
    prices: tuple[Level, ...] = Field(min_length=1, max_length=MAX_BARS)
    dates: tuple[DateMark, ...] = Field(min_length=1, max_length=6)
    blocks: tuple[Refit, ...] = Field(min_length=1, max_length=18)
    points: tuple[Observation, ...] = Field(min_length=1, max_length=MAX_POINTS)
    experiments: tuple[Experiment, ...] = Field(min_length=7, max_length=11)
    longer: ThirtyMinutes

    def _alignment(
        self,
        blocks: tuple[Refit, ...] | tuple[EnsembleRefit, ...],
        points: tuple[Observation, ...] | tuple[EnsemblePoint, ...],
        horizon: int,
    ) -> None:
        from signal_foundry.trading.rehearsal import BUFFER, LAG

        expected = tuple(
            i
            for day in self.dates
            for i in range(
                day.first + 20 + LAG, day.last + 2 - BUFFER - horizon, HORIZON
            )
        )
        if tuple(r.opened for r in points) != expected:
            raise ValueError("Incomplete session grid")
        cursor = 0
        for block in blocks:
            if (
                block.first != cursor
                or cursor >= len(points)
                or block.at != self.times[points[cursor].opened]
                or block.trained_through >= block.at
            ):
                raise ValueError("Invalid training boundary")
            cursor += block.count
        if cursor != len(points):
            raise ValueError("Inconsistent number of predictions")

    @model_validator(mode="after")
    def consistent(self) -> Self:
        n = len(self.points)
        if (
            len({self.symbol, *self.peers}) != 3
            or len(self.prices) != len(self.times)
            or any(a >= b for a, b in zip(self.times, self.times[1:], strict=False))
            or self.dates[0].first != 0
            or self.dates[-1].last != len(self.prices) - 1
            or any(
                a.opened + HORIZON > b.opened
                for a, b in zip(self.points, self.points[1:], strict=False)
            )
            or any(p.opened + HORIZON >= len(self.prices) for p in self.points)
        ):
            raise ValueError("Invalid rolling calendar")
        self._alignment(self.blocks, self.points, HORIZON)
        self._alignment(self.longer.blocks, self.longer.points, EXTENDED)
        if {(v.features, v.exit_rule) for v in self.longer.policies} != {
            (f, e) for f in ("own", "peers") for e in ("recheck", "band")
        }:
            raise ValueError("Missing decision policy")
        for trial in self.longer.policies:
            if (
                len(trial.path.values) != len(self.times)
                or len(trial.path.daily) != len(self.dates)
                or trial.path.decisions != len(self.longer.points)
                or any(d.closed - d.opened > EXTENDED for d in trial.path.deals)
            ):
                raise ValueError("Misaligned 30-minute trade")
        expected = {("momentum", "own")}
        # The original report keeps both optional names and its original denominator.
        # New cohorts must identify their worker and may only request XGBoost.
        legacy = self.version == "rolling-1"
        optional = {"xgboost", "catboost"} if legacy else {"xgboost"}
        if (
            legacy != (self.worker is None)
            or len(set(self.unavailable)) != len(self.unavailable)
            or not set(self.unavailable) <= optional
        ):
            raise ValueError("Invalid worker or model set for this report version")
        models = ({"neural", "histogram", "q_learning"} | optional) - set(
            self.unavailable
        )
        expected.update((model, feat) for model in models for feat in ("own", "peers"))
        if len(expected) != len(self.experiments) or expected != {
            (x.model, x.features) for x in self.experiments
        }:
            raise ValueError("Incomplete paired experiment")
        for fit in self.experiments:
            if (
                len(fit.path.values) != len(self.times)
                or len(fit.path.daily) != len(self.dates)
                or fit.path.decisions != n
                or len(fit.long_targets) != n
                or (fit.forecasts_bps is None)
                != (fit.model in {"momentum", "q_learning"})
                or (fit.forecasts_bps is None) != (fit.training_mae_bps is None)
                or (
                    fit.training_mae_bps is not None
                    and len(fit.training_mae_bps) != len(self.blocks)
                )
                or (fit.forecasts_bps is not None and len(fit.forecasts_bps) != n)
            ):
                raise ValueError("Misaligned experiment path")
        reconcile(self)
        return self
