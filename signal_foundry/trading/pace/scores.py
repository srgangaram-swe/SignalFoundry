"""Statistics for forecasts scored on the identical universe at both exits."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, StrictInt, model_validator

from signal_foundry.trading.models import Record
from signal_foundry.trading.pace.schedule import COUNT, HORIZONS, MAX_TRIPS, VIEWS, View
from signal_foundry.trading.policy_lab.opening_contract import (
    PRICE_LIMIT,
    Error,
    Finite,
)
from signal_foundry.trading.policy_lab.plan import FEE


class ErrorScore(Record):
    view: View
    hold: Literal[5, 15]
    examples: StrictInt = Field(ge=32, le=18000)
    train: Error
    observations: StrictInt = Field(ge=1, le=4500)
    zero: Error
    test: Error
    ranked: StrictInt = Field(ge=0, le=COUNT)
    rank: Finite | None

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if (
            self.ranked * 3 > self.observations
            or (self.ranked == 0) != (self.rank is None)
            or (self.rank is not None and abs(self.rank) > 1)
        ):
            raise ValueError("Invalid rank correlation")
        return self


class Session(Record):
    available: StrictInt = Field(ge=1, le=4500)
    missing: StrictInt = Field(ge=0, le=5850)
    opportunities: tuple[Error, ...] = Field(
        min_length=MAX_TRIPS + 1, max_length=MAX_TRIPS + 1
    )
    scheduled: tuple[Error, ...] = Field(
        min_length=MAX_TRIPS + 1, max_length=MAX_TRIPS + 1
    )
    frictionless: Error
    scores: tuple[ErrorScore, ...] = Field(min_length=14, max_length=14)

    @model_validator(mode="after")
    def aligned(self) -> Self:
        # A decision uses the next open and a full holding period. The
        # following decision must come strictly after that sale.
        limit = min(self.available, 1 + (COUNT - 1) // (2 + min(HORIZONS)))
        peak = self.scheduled[limit]
        max_cost = 2 * limit * float(PRICE_LIMIT) * FEE / 10_000
        if (
            any(
                s > o or s > peak
                for s, o in zip(self.scheduled, self.opportunities, strict=True)
            )
            or not peak
            <= self.frictionless
            <= min(limit * float(PRICE_LIMIT), peak + max_cost + 1e-8)
            or self.frictionless != round(self.frictionless, 8)
        ):
            raise ValueError("Invalid scheduled opportunity or zero-cost comparison")
        if tuple((s.view, s.hold) for s in self.scores) != tuple(
            (v, h) for v in VIEWS for h in HORIZONS
        ):
            raise ValueError("Missing or disordered model and exit pairs")
        for k in range(2):
            reference = self.scores[k]
            if (
                reference.observations > self.available
                or self.available - reference.observations > 2 * self.missing
            ):
                raise ValueError("Missing test observations")
            for current in self.scores[k::2]:
                if (current.examples, current.observations, current.zero) != (
                    reference.examples,
                    reference.observations,
                    reference.zero,
                ):
                    raise ValueError("The model views used different labels")
        return self
