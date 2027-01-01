"""An offline-only paper drill with separate client and synthetic venue state."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from signal_foundry.boundary import decode
from signal_foundry.process import execute
from signal_foundry.trading.models import Amount, Nonnegative, Positive, Record, Side

PREFIX = "signal-foundry-paper-drill-"


class Incident(Record):
    """The first process exits without a receipt for its only simulated order."""

    observed_symbols: Literal[3]
    stale_clock: Literal["market_clock"]
    stale_preflight: Literal["market_session"]
    unqualified_cycle: Literal["resource_unavailable"]
    acknowledgment: Literal["provider_uncertain"]


class Balance(Record):
    side: Side
    state: Literal["partially_filled", "filled"]
    cumulative_shares: Positive
    average_usd: Positive
    cash_usd: Amount
    held_shares: Nonnegative


class Recovery(Record):
    """Only checked aggregates cross the worker boundary."""

    stopped_cycle: Literal["paper_disabled"]
    missing_lookup: Literal["submission_unknown"]
    duplicate_claim: Literal["dispatch_conflict"]
    simulated_dispatches: Literal[2]
    simulated_acceptances: Literal[2]
    starting_cash_usd: Amount
    balances: tuple[Balance, Balance, Balance]
    paper_sessions_added: Literal[0]
    live_authorized: Literal[False]


def _phase(state: Path, phase: Literal["begin", "recover"]) -> object:
    worker = Path(__file__).with_name("_worker.py").resolve()
    response = execute(
        [sys.executable, "-I", "-B", str(worker), phase],
        cwd=state,
        environment={"PATH": "/usr/bin:/bin"},
        payload=b"",
        cancel=threading.Event(),
        timeout=10,
        maximum_output=4096,
    )
    return decode(response, 4096)


def run() -> dict[str, object]:
    """Run two bounded, isolated processes with no inherited account settings.

    Both use one new private temporary directory. Remove it on success or
    failure, including worker timeouts. Never accept an operator state path.
    A worker or schema failure aborts the exercise without partial results.
    """
    with TemporaryDirectory(prefix=PREFIX) as directory:
        state = Path(directory).resolve()
        incident = Incident.model_validate(_phase(state, "begin"))
        recovery = Recovery.model_validate(_phase(state, "recover"))
    return {
        "environment": "offline-simulation",
        "fixture_only": True,
        "broker_submissions": 0,
        "paper_qualified": False,
        "before_restart": incident.wire(),
        "after_restart": recovery.wire(),
    }
