"""Bounded daily leaderboards over immutable completed research jobs.

Compare only identical data calendars, controls and builds. Re-read at most
eight hash-verified reports without retaining their equity curves. O(8 B) time
and O(B) workspace for B bounded evidence bytes. No training or broker reads.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import Field, model_validator

from signal_foundry.boundary import FoundryError, encode
from signal_foundry.contracts import (
    Contract,
    Digest,
    EvidenceTable,
    Identifier,
    JobState,
    Parameter,
    ResearchEvidence,
    Scalar,
)
from signal_foundry.store import Store

MAX_REPORTS = 8


class DailyScore(Contract):
    model: Identifier
    baseline: bool
    job_id: Digest
    configuration: Digest
    parameters: tuple[Parameter, ...] = Field(max_length=16)
    net: float
    drawdown: float = Field(le=0)
    best_day: float
    worst_day: float
    two_percent_days: int = Field(ge=0, le=2048, strict=True)
    target_days: int = Field(ge=0, le=2048, strict=True)
    invested_days: int = Field(ge=0, le=2048)
    rank: int | None = Field(default=None, ge=1, le=32)


class Cohort(Contract):
    identity: Digest
    source: Literal["bundle", "synthetic"]
    strategy: Identifier
    rebalance_days: int = Field(ge=1, le=21)
    first: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    last: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    sessions: int = Field(ge=1, le=2048)
    scores: tuple[DailyScore, ...] = Field(min_length=1, max_length=32)
    passive: DailyScore | None

    @model_validator(mode="after")
    def validate_counts(self) -> Cohort:
        """Both targets include every session. The 5% days also clear 2%."""
        for row in (*self.scores, self.passive):
            if row is not None and (
                not row.target_days <= row.two_percent_days <= self.sessions
                or row.invested_days > self.sessions
            ):
                raise ValueError("Inconsistent daily counts for this calendar")
        return self


class DailyBoard(Contract):
    mode: Literal["development_simulation"] = "development_simulation"
    live_authorized: Literal[False] = False
    completed: int = Field(ge=0, le=64)
    checked: int = Field(ge=0, le=MAX_REPORTS)
    omitted: int = Field(ge=0, le=MAX_REPORTS)
    cohorts: tuple[Cohort, ...] = Field(max_length=MAX_REPORTS)


def _number(value: Scalar) -> Decimal:
    if type(value) not in (float, int):
        raise ValueError("Missing daily equity observation")
    return Decimal(str(value))


def _score(
    curve: EvidenceTable,
    job: str,
    model: str,
    config: str,
    baseline: bool,
    parameters: tuple[Parameter, ...],
) -> tuple[list[str], DailyScore]:
    """Use full precision curve returns with the simulated balance at time zero."""
    if not curve.rows or curve.total_rows != len(curve.rows):
        raise ValueError("Truncated daily curve")
    columns = {c.name: i for i, c in enumerate(curve.columns)}
    dates: list[str] = []
    changes = []
    prior = peak = Decimal(1)
    drawdown = Decimal(0)
    active = hits = two_percent = 0
    for row in curve.rows:
        day = row[columns["date"]]
        if (
            not isinstance(day, str)
            or date.fromisoformat(day).isoformat() != day
            or (dates and dates[-1] >= day)
        ):
            raise ValueError("Nonchronological daily path")
        dates.append(day)
        equity = 1 + _number(row[columns["cumulative_return"]])
        exposure = _number(row[columns["gross_exposure"]])
        if equity <= 0 or exposure < 0:
            raise ValueError("Invalid equity or gross exposure")
        peak = max(peak, equity)
        drawdown = min(drawdown, equity / peak - 1)
        change = equity / prior - 1
        changes.append(change)
        # Compare the original levels, before division or display rounding.
        two_percent += int(equity >= prior * Decimal("1.02"))
        hits += int(equity >= prior * Decimal("1.05"))
        active += int(exposure > 0)
        prior = equity
    return dates, DailyScore(
        model=model,
        baseline=baseline,
        job_id=job,
        configuration=config,
        parameters=parameters,
        net=float(prior - 1),
        drawdown=float(drawdown),
        best_day=float(max(changes)),
        worst_day=float(min(changes)),
        two_percent_days=two_percent,
        target_days=hits,
        invested_days=active,
    )


def _read(
    e: ResearchEvidence, job: str
) -> tuple[str, list[str], list[DailyScore], DailyScore | None]:
    request = e.request
    dates: list[str] = []
    results = []
    tables = {t.name: t for t in e.tables}
    for index, model in enumerate((request.model.name, *request.baselines)):
        baseline = index > 0
        config = (
            hashlib.sha256(encode([model])).hexdigest()
            if baseline
            else request.model.digest()
        )
        calendar, score = _score(
            tables["equity_" + model],
            job,
            model,
            config,
            baseline,
            () if baseline else request.model.parameters,
        )
        if dates and dates != calendar:
            raise ValueError("Unequal dates within job")
        dates = calendar
        results.append(score)
    passive = None
    if "passive_reference" in tables:
        calendar, passive = _score(
            tables["passive_reference"],
            job,
            "equal_weight_hold",
            hashlib.sha256(b"equal_weight_hold_v1").hexdigest(),
            True,
            (),
        )
        if dates != calendar:
            raise ValueError("Unequal passive dates")
    fields = [
        e.data_identity,
        e.code_hash,
        e.source_code_hash,
        e.environment_hash,
        request.model_dump(mode="json", exclude={"model"}),
        dates,
    ]
    return hashlib.sha256(encode(fields)).hexdigest(), dates, results, passive


@dataclass
class _Group:
    source: Literal["bundle", "synthetic"]
    strategy: str
    rebalance_days: int
    dates: list[str]
    passive: DailyScore | None
    scores: dict[str, DailyScore] = field(default_factory=dict)

    def add(self, rows: list[DailyScore], passive: DailyScore | None) -> None:
        if (self.passive is None) != (passive is None) or (
            self.passive
            and passive
            and self.passive.model_copy(update={"job_id": passive.job_id}) != passive
        ):
            raise FoundryError(
                "ranking_conflict",
                "Passive controls disagree across matching runs.",
                409,
            )
        for row in rows:
            old = self.scores.get(row.configuration)
            if old and old.model_copy(update={"job_id": row.job_id}) != row:
                raise FoundryError(
                    "ranking_conflict",
                    "Repeated runs disagree. Compare the saved evidence.",
                    409,
                )
            self.scores.setdefault(row.configuration, row)

    def finish(self, identity: str) -> Cohort:
        scores = sorted(
            self.scores.values(),
            key=lambda s: (s.invested_days == 0, -s.net, s.model, s.configuration),
        )
        ranked = []
        rank = 1
        previous = None
        for i, s in enumerate(scores, 1):
            if s.net != previous:
                rank = i
            ranked.append(s.model_copy(update={"rank": rank}) if s.invested_days else s)
            previous = s.net
        return Cohort(
            identity=identity,
            source=self.source,
            strategy=self.strategy,
            rebalance_days=self.rebalance_days,
            first=self.dates[0],
            last=self.dates[-1],
            sessions=len(self.dates),
            scores=tuple(ranked),
            passive=self.passive,
        )


def rank_daily(store: Store) -> DailyBoard:
    """Skip partial reports. Integrity failures or rerun conflicts block ranking."""
    jobs = [j for j in store.list().jobs if j.state == JobState.SUCCEEDED]
    checked = jobs[:MAX_REPORTS]
    groups: dict[str, _Group] = {}
    missing = 0
    for job in checked:
        evidence = store.evidence(job.job_id)
        try:
            key, dates, scores, passive = _read(evidence, job.job_id)
        except (ValueError, KeyError, ArithmeticError):
            missing += 1
            continue
        group = groups.setdefault(
            key,
            _Group(
                evidence.request.data.kind,
                evidence.request.strategy,
                evidence.request.costs.rebalance_days,
                dates,
                passive,
            ),
        )
        group.add(scores, passive)
    return DailyBoard(
        completed=len(jobs),
        checked=len(checked),
        omitted=missing,
        cohorts=tuple(group.finish(key) for key, group in groups.items()),
    )
