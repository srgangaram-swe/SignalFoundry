"""Validate and export the fixed five-day synthetic policy example."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, FiniteFloat, model_validator

from signal_foundry.boundary import encode, read_file
from signal_foundry.trading.models import Record
from signal_foundry.trading.policy_lab.contracts import (
    EXECUTE,
    NEWS,
    SELECT,
    Mode,
    PolicyReport,
)

BASE = Path(__file__).resolve().parents[1] / "docs/evidence/workstation"
DEMO = "070ea5d4440176bd9ba42525b5b45c145940bd48e9dcc2a75fdd038b3f16a28e"
Five = Annotated[tuple[FiniteFloat, ...], Field(min_length=5, max_length=5)]


class Result(Record):
    method: Mode
    gross: FiniteFloat
    fees: FiniteFloat = Field(ge=0)
    net: Five


class Example(Record):
    kind: Literal["five-day-fixture-v1"] = "five-day-fixture-v1"
    rows: tuple[Result, ...]
    hindsight: Five

    @model_validator(mode="after")
    def verify(self) -> Self:
        if tuple(r.method for r in self.rows) != SELECT + NEWS + EXECUTE or any(
            abs(sum(r.net) - r.gross + r.fees) > 1e-8 for r in self.rows
        ):
            raise ValueError("Expected the complete fixed comparison")
        if any(sum(r.net) >= 0 for r in self.rows[-4:]) or not all(
            0 <= v < 10 for v in self.hindsight
        ):
            raise ValueError("Recheck the reference against the example")
        return self


def export(report: Path, output: Path) -> None:
    """Export all outcomes and costs for the fixed synthetic comparison."""
    r = PolicyReport.model_validate_json(read_file(report))
    if r.source != "fixture" or r.plan_digest != DEMO or r.backend != "xgboost":
        raise ValueError("This export accepts only the fixed five-day XGBoost fixture")
    data = Example(
        rows=tuple(
            Result(
                method=t.method,
                gross=t.totals.gross,
                fees=t.totals.costs,
                net=t.totals.daily,
            )
            for t in r.trials
            if t.totals is not None
        ),
        hindsight=tuple(v for v in r.hindsight if v is not None),
    )
    with output.open("xb") as out:
        out.write(encode(data.wire()) + b"\n")
