"""Link a fixed forecast to the exact calendar, code and input history.

One immutable local artifact per configuration and code revision. Stored models
can produce read-only forecasts, never qualification documents or order intents.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from signal_foundry.boundary import FoundryError, code_identity
from signal_foundry.trading.forecast import StudyResult, hurdle, study_symbol
from signal_foundry.trading.local_data import LocalPlan, local_bars
from signal_foundry.trading.market_time import Session, calendar, complete_days
from signal_foundry.trading.models import (
    Bar,
    Digest,
    Limits,
    PaperConfig,
    PaperConnection,
    Plan,
    Record,
    SignalPreview,
    StudySummary,
    Workbench,
)
from signal_foundry.trading.rehearsal import (
    RULES,
    Rehearsal,
    ReplayView,
    RuleResult,
    replay,
)
from signal_foundry.trading.store import Journal


class Artifact(Record):
    schema_version: Literal["minute-study-result-2"] = "minute-study-result-2"
    code_identity: Digest
    config_identity: Digest
    plan: Plan | LocalPlan
    sessions: tuple[Session, ...] = Field(min_length=5, max_length=366)
    rehearsal: Rehearsal
    instruments: tuple[StudyResult, ...] = Field(min_length=3, max_length=5)
    broker_authorized: Literal[False] = False
    decision: Literal["NO_GO"] = "NO_GO"

    def summary(self, digest: str) -> StudySummary:
        n = sum(s.closing <= self.plan.selection_end for s in self.sessions)
        return StudySummary(
            artifact=digest,
            training_days=n,
            test_days=len(self.sessions) - n,
            results=tuple(result.score for result in self.instruments),
        )


def _paper_bars(
    journal: Journal, config: PaperConfig, symbol: str
) -> tuple[str, tuple[Bar, ...]]:
    digest = journal.get("dataset/" + symbol)
    if digest is None:
        raise FoundryError(
            "data_missing", "Acquire every frozen universe symbol first."
        )
    data = journal.read_artifact(digest)
    expected = {
        "schema_version": "intraday-data-1",
        "plan_identity": config.plan.identity,
        "config_identity": config.identity,
        "calendar_identity": journal.get("calendar"),
        "symbol": symbol,
        "feed": config.plan.feed,
        "bar_seconds": 60,
        "adjustment": "raw",
    }
    if not isinstance(data, dict) or any(
        data.get(key) != val for key, val in expected.items()
    ):
        raise FoundryError("study_identity", "Acquisition and research plan disagree.")
    # Check raw pages as well as the normalized artifact before using the cache.
    pages = data.get("raw_pages")
    if not isinstance(pages, list) or not 1 <= len(pages) <= 5:
        raise FoundryError("study_identity", "Missing source page identities.")
    for page in pages:
        journal.read_artifact(page)
    return digest, tuple(Bar.model_validate(row) for row in data["bars"])


def train(
    root: Path,
    journal: Journal,
    config: PaperConfig | LocalPlan,
    directory: Path,
    now: datetime,
) -> str:
    """CPU-only, single writer. Recheck the private inputs before every fit."""
    source = code_identity(root)
    plan = config.plan if isinstance(config, PaperConfig) else config
    if plan.end > now:
        raise FoundryError("future_data", "The historical window has not closed.")
    if isinstance(config, PaperConfig):
        calendar_id = journal.get("calendar")
        if not calendar_id:
            raise FoundryError("data_missing", "Acquire the frozen universe first.")
        sessions = calendar(journal.read_artifact(calendar_id))
    else:
        sessions = config.sessions
    sessions = complete_days(plan, sessions)
    results = []
    limits = (
        Limits.model_validate(config.model_dump(include=set(Limits.model_fields)))
        if isinstance(config, PaperConfig)
        else Limits()
    )
    rehearsals: list[RuleResult] = []
    for symbol in plan.symbols:
        digest, bars = (
            _paper_bars(journal, config, symbol)
            if isinstance(config, PaperConfig)
            else local_bars(directory, config, symbol)
        )
        results.append(study_symbol(symbol, digest, bars, sessions, plan))
        rehearsals.extend(replay(symbol, bars, sessions, plan, limits))
    report = Artifact(
        rehearsal=Rehearsal(
            limits=limits,
            sessions=sum(s.opening >= plan.selection_end for s in sessions),
            results=tuple(rehearsals),
        ),
        code_identity=source,
        config_identity=config.identity,
        plan=plan,
        sessions=sessions,
        instruments=tuple(results),
    )
    if source != code_identity(root):
        raise FoundryError("study_identity", "Code changed during fitting.")
    previous = journal.get("study")
    if previous is not None:
        if report.identity != previous:
            raise FoundryError(
                "study_identity", "Replayed study differs from the frozen result."
            )
        journal.read_artifact(previous)
        return str(previous)
    digest = journal.artifact(report.wire())
    journal.set("study", digest, kind="minute_study")
    return digest


def require_study(
    root: Path, journal: Journal, config: PaperConfig | LocalPlan
) -> Artifact:
    """Recheck every binding before serving results or making a forecast."""
    digest = journal.get("study")
    if digest is None:
        raise FoundryError("study_missing", "Train the frozen model first.", 409)
    report = Artifact.model_validate(journal.read_artifact(digest))
    plan = config.plan if isinstance(config, PaperConfig) else config
    if (
        report.config_identity != config.identity
        or report.code_identity != code_identity(root)
        or report.plan != plan
        or len(report.instruments) != len(plan.symbols)
        or [(row.symbol, row.rule) for row in report.rehearsal.results]
        != [(s, c) for s in plan.symbols for c in RULES]
    ):
        raise FoundryError(
            "study_identity", "Study code, plan or universe changed.", 409
        )
    for i, item in enumerate(report.instruments):
        expected = (
            journal.get("dataset/" + plan.symbols[i])
            if isinstance(config, PaperConfig)
            else config.digests[i]
        )
        if (
            item.model.symbol != plan.symbols[i]
            or item.score.symbol != plan.symbols[i]
            or item.score.model_identity != item.model.identity
            or item.data_identity != expected
        ):
            raise FoundryError(
                "study_identity", "Input or model identity changed.", 409
            )
    return report


def read_replay(root: Path, state: Path, config: PaperConfig | LocalPlan) -> ReplayView:
    """Return the simulation linked to the trained artifact without broker IO."""
    journal = Journal(state)
    try:
        report = require_study(root, journal, config)
        return ReplayView(artifact=report.identity, simulation=report.rehearsal)
    finally:
        journal.close()


def workbench(
    root: Path, journal: Journal, config: PaperConfig | LocalPlan
) -> Workbench:
    """Return bounded aggregates only, without keychain, network or CSV reads."""
    plan = config.plan if isinstance(config, PaperConfig) else config
    available = (
        tuple(s for s in plan.symbols if journal.get("dataset/" + s))
        if isinstance(config, PaperConfig)
        else plan.symbols
    )
    digest = journal.get("study")
    summary = require_study(root, journal, config).summary(digest) if digest else None
    probe = journal.get("connection")
    preview = journal.get("preview")
    return Workbench(
        source=config.plan.feed if isinstance(config, PaperConfig) else "local_csv",
        adjustment="raw" if isinstance(config, PaperConfig) else config.adjustment,
        window=plan.window,
        cost_bps_per_side=plan.cost_bps_per_side,
        threshold_bps=plan.threshold_bps,
        hurdle_bps=hurdle(plan),
        start=plan.start,
        selection_end=plan.selection_end,
        end=plan.end,
        available=available,
        study=summary,
        connection=PaperConnection.model_validate(probe) if probe else None,
        preview=SignalPreview.model_validate(preview) if preview else None,
    )
