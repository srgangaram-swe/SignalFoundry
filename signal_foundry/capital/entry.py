"""One bounded, isolated operation. The worker never accepts a URL or order."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Literal

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from signal_foundry.boundary import FoundryError, decode, encode
from signal_foundry.capital.broker import inspect
from signal_foundry.capital.monitor import read_account
from signal_foundry.capital.performance import Mode
from signal_foundry.capital.wire import Budget, LiveReads, live_keys
from signal_foundry.trading.backtest import BacktestRequest, run
from signal_foundry.trading.local_data import load_plan
from signal_foundry.trading.models import Digest, Record
from signal_foundry.trading.service import configuration
from signal_foundry.worker import limits


class History(Record):
    operation: Literal["backtest"] = "backtest"
    config: str
    config_identity: Digest
    offline: bool
    state: str
    request: BacktestRequest


class Observe(Record):
    operation: Literal["inspect", "portfolio"]
    state: str
    account: Digest
    environment: Mode


def invoke(raw: object) -> Record:
    if isinstance(raw, dict) and raw.get("operation") == "backtest":
        work = History.model_validate(raw, strict=True)
        path = Path(work.config)
        config = load_plan(path) if work.offline else configuration(path)
        if config.identity != work.config_identity:
            raise FoundryError(
                "backtest_identity", "The plan changed. Reload the server."
            )
        return run(
            Path(__file__).resolve().parents[2],
            Path(work.state),
            config,
            path.parent,
            work.request,
        )
    task = Observe.model_validate(raw, strict=True)
    with closing(Budget(Path(task.state))) as budget, budget.exclusive():
        if task.operation == "inspect":
            if task.environment != "alpaca-live":
                raise FoundryError("live_identity", "Wrong inspection environment.")
            return inspect(LiveReads(live_keys(), budget), task.account)
        return read_account(task.environment, budget, task.account)


def main() -> int:
    try:
        limits()
        request = decode(sys.stdin.buffer.read(16385))
        payload = encode({"result": invoke(request).wire()})
    except FoundryError as exc:
        payload = encode(
            {"error": {"code": exc.code, "detail": exc.detail, "status": exc.status}}
        )
    except (
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        ArithmeticError,
        OSError,
        sqlite3.Error,
    ):
        payload = encode(
            {
                "error": {
                    "code": "monitor_contract",
                    "detail": "Cannot verify the data. Check the source.",
                    "status": 502,
                }
            }
        )
    sys.stdout.buffer.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
