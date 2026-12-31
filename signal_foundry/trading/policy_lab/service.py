"""Operator-defined inputs. No path, selection, command or trade in the client."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from signal_foundry.boundary import (
    FoundryError,
    code_identity,
    encode,
    package_identity,
)
from signal_foundry.runner import Runner
from signal_foundry.trading.models import Record
from signal_foundry.trading.policy_lab.contracts import PolicyReport
from signal_foundry.trading.policy_lab.history import load_history
from signal_foundry.trading.policy_lab.plan import (
    BLOCK,
    MINUTES,
    SLOTS,
    Plan,
    Work,
    read_plan,
)


def _within_budget(result: PolicyReport, plan: Plan) -> bool:
    """Apply the operator's tighter bounds to worker data."""
    stocks = len(plan.symbols)
    if result.missing_minutes > len(plan.days) * stocks * MINUTES:
        return False
    prior = len(plan.days) - plan.test_days
    for index, fold in enumerate(result.refits):
        day, slot = divmod(index * BLOCK, SLOTS)
        maximum = (min(20, prior + day) * SLOTS + slot) * stocks
        if fold.examples > maximum:
            return False
    return True


class PolicyRequest(Record):
    """Empty by design. Use only the panel chosen at server startup."""


class PolicyLab:
    """One broker-free panel. Only an explicit comparison starts a new fit."""

    def __init__(
        self, root: Path, state: Path, panel: Path, history: Path | None = None
    ) -> None:
        self.root = root
        self.panel = panel.absolute()
        self.plan = read_plan(self.panel)
        self.history = load_history(root, history, self.plan) if history else None
        self.runner = Runner(root, state)

    def compare(self) -> PolicyReport:
        job = Work(location=str(self.panel), plan_digest=self.plan.identity)
        output = self.runner.call("alphaforge", "policy-lab", {"request": job.wire()})
        try:
            result = PolicyReport.model_validate_json(encode(output))
        except ValidationError as exc:
            raise FoundryError(
                "policy_contract", "The worker comparison did not reconcile.", 502
            ) from exc
        p = self.plan
        if (
            result.build != code_identity(self.root)
            or result.plan_digest != p.identity
            or result.worker.package != package_identity(self.root, "alphaforge")
            or not _within_budget(result, p)
            or (result.opening is not None) != (p.version == "selection-opening-1")
            or (result.technical is not None) != (p.version == "selection-technical-1")
            or result.source != p.source
            or result.backend != p.backend
            or result.days != p.days[-p.test_days :]
            or result.symbols != p.symbols
            or (p.event_digest is None) != (result.events is None)
        ):
            raise FoundryError(
                "policy_identity",
                "The returned study identifies different inputs.",
                502,
            )
        return result
