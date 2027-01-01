"""Bounded private input contract for a cross-sectional historical comparison."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from signal_foundry.boundary import FoundryError, decode, private_directory, read_file
from signal_foundry.trading.models import Digest, Record, Symbol

Day = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
Backend = Literal["xgboost", "histogram"]
Source = Literal["fixture", "historical"]
MINUTES = 390
LOOKBACK = 20
HOLD = 30
LAST_DELAY = 5
INTERVAL = 40
ARRIVALS = tuple(range(LOOKBACK + 1, MINUTES - HOLD - 10, INTERVAL))
SLOTS = len(ARRIVALS)
BLOCK = 3
CAPITAL = 500
FEE = 10
ENTRY_CAP = 90
TARGET = 10
SEED = 17
# Gross return needed to pay a fee on each side, plus 10 bp of margin.
HURDLE = 2 * FEE / (1 - FEE / 10000) + 10


def validate_days(days: tuple[str, ...]) -> None:
    if tuple(sorted(set(days))) != days or any(
        date.fromisoformat(d).weekday() >= 5 for d in days
    ):
        raise ValueError("Expected distinct full exchange dates in increasing order")


class Plan(Record):
    version: Literal[
        "selection-execution-1", "selection-opening-1", "selection-technical-1"
    ]
    source: Source
    backend: Backend
    symbols: tuple[Symbol, ...] = Field(min_length=3, max_length=15)
    digests: tuple[Digest, ...] = Field(min_length=3, max_length=15)
    days: tuple[Day, ...] = Field(min_length=9, max_length=25)
    test_days: int = Field(ge=1, le=5, strict=True)
    event_digest: Digest | None
    event_model: Literal["distilbert-sst2-714eb0fa", "fixture"] | None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        validate_days(self.days)
        if (
            self.version != "selection-execution-1"
            and len(self.days) - self.test_days != 20
        ):
            raise ValueError("Single-trade comparisons require twenty prior sessions")
        if not 8 <= len(self.days) - self.test_days <= 20:
            raise ValueError(
                "Supply 8 to 20 complete historical sessions before testing"
            )
        if (
            len(self.symbols) != len(self.digests)
            or len(set(self.symbols)) != len(self.symbols)
            or len(set(self.digests)) != len(self.digests)
        ):
            raise ValueError("Each distinct stock needs one distinct hash")
        if (self.event_digest is None) != (self.event_model is None) or (
            self.event_model is not None
            and (self.event_model == "fixture") != (self.source == "fixture")
        ):
            raise ValueError("Event input and provenance must agree")
        return self


def read_plan(path: Path) -> Plan:
    private_directory(path.parent)
    try:
        return Plan.model_validate(decode(read_file(path, 16384)))
    except ValueError as exc:
        raise FoundryError(
            "policy_plan", "Check the offline policy study plan.", 422
        ) from exc


class Work(Record):
    """The operator selects the path. A browser never supplies a file or text."""

    location: str = Field(min_length=1, max_length=2048)
    plan_digest: Digest
