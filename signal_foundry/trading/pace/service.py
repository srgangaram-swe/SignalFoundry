"""Operator-only configuration. A browser can request only a frozen replay."""

from __future__ import annotations

from pathlib import Path

from signal_foundry.boundary import (
    MAX_EVIDENCE_BYTES,
    FoundryError,
    code_identity,
    decode,
    encode,
    package_identity,
)
from signal_foundry.runner import Runner
from signal_foundry.trading.pace.contracts import PaceHistory, PacePanel
from signal_foundry.trading.pace.schedule import LOOKBACK
from signal_foundry.trading.policy_lab.history import verified_archive
from signal_foundry.trading.policy_lab.plan import Work, read_plan

MAX_PANELS = 12


class PaceLab:
    """Verify a named point-in-time panel and optional read-only historical replays."""

    def __init__(
        self, root: Path, state: Path, panel: Path, archive: Path | None = None
    ) -> None:
        self.root = root
        self.panel = panel.absolute()
        self.plan = read_plan(self.panel)
        if (
            self.plan.event_digest
            or len(self.plan.days) != LOOKBACK + self.plan.test_days
        ):
            raise FoundryError("pace_plan", "Use twenty prior days without news.", 422)
        self.runner = Runner(root, state)
        self.history = self._open(archive) if archive else None

    def _validate(self, data: PaceHistory) -> PaceHistory:
        plan = self.plan
        first = data.blocks[0]
        if (
            first.build != code_identity(self.root)
            or first.worker.package != package_identity(self.root, "alphaforge")
            or first.source != plan.source
            or first.symbols != plan.symbols
            or first.backend != plan.backend
            or not any(
                b.plan_digest == plan.identity
                and b.days == plan.days[-plan.test_days :]
                for b in data.blocks
            )
        ):
            raise FoundryError(
                "pace_identity", "Verify the timing study and its checkout.", 409
            )
        encode(data.wire())
        return data

    def _open(self, archive: Path) -> PaceHistory:
        lines = verified_archive(archive).split(b"\n", MAX_PANELS)
        try:
            if len(lines) > MAX_PANELS:
                raise ValueError("Unexpected panel count")
            panels = tuple(
                PacePanel.model_validate(decode(b, MAX_EVIDENCE_BYTES)) for b in lines
            )
            return self._validate(PaceHistory(blocks=panels))
        except ValueError as exc:
            raise FoundryError(
                "pace_archive", "Check the saved timing reports.", 422
            ) from exc

    def compare(self) -> PaceHistory:
        job = Work(location=str(self.panel), plan_digest=self.plan.identity)
        result = self.runner.call("alphaforge", "pace-study", {"request": job.wire()})
        try:
            panel = PacePanel.model_validate_json(encode(result))
            return self._validate(PaceHistory(blocks=(panel,)))
        except ValueError as exc:
            raise FoundryError(
                "pace_worker", "The timing evidence did not reconcile.", 502
            ) from exc
