"""Publish only aggregates of the three locked five-day synthetic fixtures."""

from __future__ import annotations

import argparse
import math
from itertools import product
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, FiniteFloat, StrictInt, model_validator

from foundry_build import opening_reference, pace_reference, technical_reference
from foundry_build.policy_history import publish_files
from signal_foundry.boundary import encode, read_file
from signal_foundry.trading.models import Digest, Record
from signal_foundry.trading.pace.contracts import PaceHistory, PacePanel
from signal_foundry.trading.pace.schedule import ACCOUNTS, HORIZONS, RULES, VIEWS, View
from signal_foundry.trading.policy_lab.contracts import PolicyReport, Toolchain
from signal_foundry.trading.policy_lab.opening_contract import METHODS, TECH

EXPECTED = (
    "509604a7ee4834078e20097f5f38de71726d26c8c050a9343deaa1e5e444f164",
    "cccfb3defc6059e4c8fbc451f13a897ee1bd683613eb08178241bf819a08c308",
    "66a7ab1562d3cf41528cd9740dc768d5be01bae8148f3645b5a845ec5ca43f07",
)
PUBLIC = Path(__file__).resolve().parents[1] / "docs/evidence/workstation"
NonNegative = Annotated[FiniteFloat, Field(ge=0)]


class Flow(Record):
    method: str
    trips: StrictInt = Field(ge=0, le=45)
    gross: FiniteFloat
    fees: NonNegative
    net: FiniteFloat
    doubled: FiniteFloat
    targets: StrictInt = Field(ge=0, le=5)
    daily: tuple[FiniteFloat, ...] = Field(min_length=5, max_length=5)

    @model_validator(mode="after")
    def balances(self) -> Self:
        if (
            abs(self.gross - self.fees - self.net) > 1e-8
            or abs(self.net - self.fees - self.doubled) > 1e-8
            or abs(math.fsum(self.daily) - self.net) > 1e-8
            or sum(x >= 10 for x in self.daily) != self.targets
            or (self.trips == 0) != (self.fees == 0)
        ):
            raise ValueError("Five-day cash flows disagree")
        return self


class Forecast(Record):
    view: View
    hold: Literal[5, 15]
    rows: Literal[7500]
    train: NonNegative
    zero: NonNegative
    test: NonNegative


class Hindsight(Record):
    """Daily ceiling in dollars when the full 45 trips are available."""

    scheduled: NonNegative
    frictionless: NonNegative
    flexible: NonNegative

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if (
            not self.scheduled <= self.flexible <= 4500
            or not self.scheduled
            <= self.frictionless
            <= min(4300, self.scheduled + 8.6 + 1e-8)
        ):
            raise ValueError("Impossible timing comparison")
        return self


class Examples(Record):
    kind: Literal["synthetic-studies-v2"] = "synthetic-studies-v2"
    seed: Literal[17] = 17
    training_sessions: Literal[20] = 20
    stocks: Literal[5] = 5
    test_sessions: Literal[5] = 5
    charge_bps_per_side: Literal[10] = 10
    worker: Toolchain
    build: Digest
    plans: tuple[Digest, ...]
    morning: tuple[Flow, ...]
    timing: tuple[Flow, ...]
    forecasts: tuple[Forecast, ...]
    shared_ceiling: NonNegative
    scheduled_ceiling: NonNegative
    hindsight: tuple[Hindsight, ...] = Field(min_length=5, max_length=5)

    @model_validator(mode="after")
    def verify(self) -> Self:
        labels = tuple(a + "." + r for a, r in product(ACCOUNTS, RULES))
        if (
            self.plans != EXPECTED
            or not self.worker.xgboost
            or tuple(r.method for r in self.morning) != METHODS + TECH
            or tuple(r.method for r in self.timing) != labels
            or tuple((f.view, f.hold) for f in self.forecasts)
            != tuple(product(VIEWS, HORIZONS))
            or any(
                f.zero != self.forecasts[i % 2].zero
                for i, f in enumerate(self.forecasts)
            )
            or any(r.trips > 5 for r in self.morning)
            or not max(d.flexible for d in self.hindsight)
            <= self.shared_ceiling
            <= sum(d.flexible for d in self.hindsight) + 1e-8
            or not max(d.scheduled for d in self.hindsight)
            <= self.scheduled_ceiling
            <= min(self.shared_ceiling, sum(d.scheduled for d in self.hindsight) + 1e-8)
            or any(r.net > self.scheduled_ceiling + 1e-8 for r in self.timing)
            or any(
                amount > bound.scheduled + 1e-8
                for r in self.timing
                for amount, bound in zip(r.daily, self.hindsight, strict=True)
            )
        ):
            raise ValueError("Use the complete registered synthetic comparison")
        return self


def collect(folder: Path) -> Examples:
    """Read three synthetic CLI reports. Reject substitutions before aggregation."""
    first = PolicyReport.model_validate_json(read_file(folder / "opening.json"))
    second = PolicyReport.model_validate_json(read_file(folder / "technical.json"))
    pace = PacePanel.model_validate_json(read_file(folder / "pace.json"))
    reports: tuple[PolicyReport | PacePanel, ...] = (first, second, pace)
    for report, digest in zip(reports, EXPECTED, strict=True):
        if (
            report.source != "fixture"
            or report.backend != "xgboost"
            or report.plan_digest != digest
            or report.build != pace.build
            or report.worker != pace.worker
            or report.days != pace.days
            or report.symbols != pace.symbols
        ):
            raise ValueError("Use only the three pinned demonstration fixtures")
    early = opening_reference.summary([first])["methods"]
    hour = technical_reference.summary([second])["methods"]
    morning = []
    for outcomes, days in ((early, first.opening), (hour, second.technical)):
        if not days:
            raise ValueError("Missing single-trade study")
        for i, row in enumerate(outcomes):
            morning.append(
                Flow(
                    method=row["method"],
                    trips=row["trips"],
                    gross=row["gross"],
                    fees=row["fees"],
                    net=row["net"],
                    doubled=row["doubled"],
                    targets=row["at_goal"],
                    daily=tuple(_settled(d.orders[i].net) for d in days),
                )
            )
    evidence = pace_reference.summarize(PaceHistory(blocks=(pace,)))
    timing = tuple(
        Flow(
            method=row["name"],
            trips=row["trips"],
            gross=row["gross"],
            fees=row["fees"],
            net=row["net"],
            doubled=row["double_cost"],
            targets=row["goals"],
            daily=tuple(_settled(d.net) for d in book.sessions),
        )
        for row, book in zip(evidence["books"], pace.books, strict=True)
    )
    forecasts = tuple(
        Forecast(
            view=v["view"],
            hold=v["hold"],
            rows=v["rows"],
            train=v["train"],
            zero=v["zero"],
            test=v["test"],
        )
        for v in evidence["scores"]
    )
    return Examples(
        worker=pace.worker,
        build=pace.build,
        plans=EXPECTED,
        morning=tuple(morning),
        timing=timing,
        forecasts=forecasts,
        shared_ceiling=pace.envelope[-1],
        scheduled_ceiling=pace.scheduled_envelope[-1],
        hindsight=tuple(
            Hindsight(
                scheduled=d.scheduled[-1],
                frictionless=d.frictionless,
                flexible=d.opportunities[-1],
            )
            for d in pace.sessions
        ),
    )


def _settled(value: float | None) -> float:
    if value is None:
        raise ValueError("Cannot publish an interrupted example")
    return value


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args(argv)
    payload = encode(collect(args.folder).wire())
    publish_files({args.output: payload})


if __name__ == "__main__":
    main()
