"""Bounded worker and monitor admission. One optional account per process."""

from __future__ import annotations

import getpass
import re
import sys
import threading
import time
import warnings
from pathlib import Path

from pydantic import ValidationError

from signal_foundry.boundary import FoundryError, decode, encode, private_directory
from signal_foundry.capital.broker import Inspection
from signal_foundry.capital.entry import History, Observe
from signal_foundry.capital.performance import Mode, Portfolio
from signal_foundry.capital.ticket import digest, require
from signal_foundry.capital.wire import clean_environment
from signal_foundry.process import execute
from signal_foundry.trading.backtest import BacktestRequest, Tape
from signal_foundry.trading.models import Record
from signal_foundry.trading.service import PaperService, StudyService, WorkerError


def dispatch[Response: Record](
    root: Path, request: History | Observe, response: type[Response]
) -> Response:
    if isinstance(request, Observe):
        clean_environment()
    payload = execute(
        [sys.executable, "-I", str(root / "signal_foundry/capital/entry.py")],
        cwd=root,
        environment={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"},
        payload=encode(request.wire(), 16384),
        cancel=threading.Event(),
        timeout=(
            10
            if isinstance(request, Observe) and request.operation == "portfolio"
            else 25
        ),
    )
    raw = decode(payload, 4 << 20)
    try:
        if not isinstance(raw, dict) or set(raw) not in ({"error"}, {"result"}):
            raise FoundryError("operator_protocol", "Invalid operation response.", 502)
        if "error" in raw:
            error = WorkerError.model_validate(raw["error"])
            raise FoundryError(error.code, error.detail, error.status)
        return response.model_validate(raw["result"])
    except ValidationError as exc:
        raise FoundryError(
            "operator_protocol", "Invalid operation response.", 502
        ) from exc


def backtest(service: PaperService | StudyService, request: BacktestRequest) -> Tape:
    work = History(
        state=str(service.state),
        config=str(service.config_path),
        config_identity=service.config.identity,
        offline=isinstance(service, StudyService),
        request=request,
    )
    result = dispatch(service.root, work, Tape)
    require(
        result.artifact == request.artifact and result.symbol == request.symbol,
        "backtest_identity",
        "Mismatched backtest response.",
    )
    return result


def account_number(mode: Mode) -> str:
    """Prompt directly on a terminal. Only a digest enters the worker."""
    clean_environment()
    require(
        sys.stdin.isatty() and sys.stderr.isatty(),
        "terminal_required",
        "Use a private interactive Terminal for the read-only monitor.",
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            value = getpass.getpass(
                f"{mode.upper()} account number (hidden, not a key): "
            )
    except (getpass.GetPassWarning, OSError, EOFError):
        raise FoundryError("watch_input", "Cannot hide terminal input.") from None
    require(
        bool(re.fullmatch("[a-zA-Z0-9_-]{1,64}", value)),
        "watch_identity",
        "Check the account number format.",
    )
    return digest(value)


class Monitor:
    """Single-flight polling. No background thread. All viewers share one snapshot."""

    def __init__(self, root: Path, state: Path, mode: Mode) -> None:
        self.root = root.absolute()
        self.mode = mode
        account = account_number(mode)
        directory = private_directory(state / "account-watch" / mode, create=True)
        self._work = Observe(
            operation="portfolio",
            account=account,
            state=str(directory),
            environment=mode,
        )
        self._lock = threading.Lock()
        self._next = 0.0
        self._cached: Portfolio | None = None

    def inspect_live(self) -> Inspection:
        require(
            self.mode == "alpaca-live", "live_identity", "Wrong account environment."
        )
        return dispatch(
            self.root,
            self._work.model_copy(update={"operation": "inspect"}),
            Inspection,
        )

    def read(self) -> Portfolio:
        if not self._lock.acquire(blocking=False):
            raise FoundryError(
                "watch_busy", "Another account read is in progress.", 409
            )
        try:
            clock = time.monotonic()
            if clock < self._next:
                if self._cached is None:
                    raise FoundryError(
                        "watch_wait", "Wait for the next account refresh.", 429
                    )
                return self._cached
            self._cached = None
            self._next = clock + 4.75
            fresh = dispatch(self.root, self._work, Portfolio)
            require(
                fresh.environment == self.mode and fresh.observed_at is not None,
                "watch_identity",
                "The monitor received a different account type.",
            )
            self._cached = fresh
            return fresh
        finally:
            self._lock.release()
