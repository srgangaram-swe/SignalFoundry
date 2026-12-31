"""Shared HTTP and CLI entry. Only a local, offline study may start a fit."""

from __future__ import annotations

from pydantic import ValidationError

from signal_foundry.boundary import (
    FoundryError,
    code_identity,
    encode,
    package_identity,
)
from signal_foundry.runner import Runner
from signal_foundry.trading.backtest import BacktestRequest
from signal_foundry.trading.rolling.contracts import RollingReport, RollingWork
from signal_foundry.trading.service import PaperService, StudyService


def rolling(
    desk: StudyService | PaperService, selection: BacktestRequest
) -> RollingReport:
    """Run one isolated comparison using trusted local paths, never browser paths."""
    if not isinstance(desk, StudyService):
        raise FoundryError(
            "offline_required", "Select an offline three-symbol study.", 409
        )
    request = RollingWork(
        state=str(desk.state),
        config=str(desk.config_path),
        config_identity=desk.config.identity,
        selection=selection,
    )
    output = Runner(desk.root, desk.state / "rolling-cache").call(
        "alphaforge", "rolling-study", {"request": request.wire()}
    )
    try:
        report = RollingReport.model_validate_json(encode(output))
    except ValidationError as exc:
        raise FoundryError(
            "rolling_contract", "Worker returned an invalid study.", 502
        ) from exc
    if (
        report.version != "rolling-2"
        or report.worker != package_identity(desk.root, "alphaforge")
        or report.build != code_identity(desk.root)
        or report.symbol != selection.symbol
        or report.artifact != selection.artifact
        or report.peers
        != tuple(v for v in desk.config.symbols if v != selection.symbol)
    ):
        raise FoundryError(
            "rolling_identity", "Worker returned another experiment.", 502
        )
    return report
