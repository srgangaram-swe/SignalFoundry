"""Private worker entry; only fixed operations can use paper/data credentials."""

from __future__ import annotations

import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pydantic import ValidationError

from signal_foundry.boundary import FoundryError, decode, encode
from signal_foundry.trading.engine import Engine
from signal_foundry.trading.local_data import load_plan
from signal_foundry.trading.models import Digest, Record
from signal_foundry.trading.news import HeadlineRead, acquire_news
from signal_foundry.trading.service import (
    Action,
    PaperResult,
    configuration,
    offline_status,
)
from signal_foundry.trading.store import Journal
from signal_foundry.trading.study import train
from signal_foundry.worker import limits


class Request(Record):
    state: str
    config: str
    config_identity: Digest
    offline: bool
    action: Action | HeadlineRead
    expected_number: Digest | None = None


def _paper(
    engine: Engine,
    action: Action | HeadlineRead,
    directory: Path,
    *,
    expected_number: str | None = None,
) -> PaperResult:
    journal = engine.journal
    artifact = account_digest = None
    symbol = action.symbol or ""
    if action.operation == "initialize":
        engine.initialize()
    else:
        engine.bound()
        if action.operation == "probe":
            account_digest = engine.probe(expected_number=expected_number)
        elif action.operation == "market":
            if action.symbol is not None:
                raise FoundryError(
                    "market_symbol", "The configured watchlist is fixed."
                )
            engine.market()
        elif action.operation == "preflight":
            engine.preflight(symbol)
        elif action.operation == "acquire":
            engine.acquire(symbol)
            artifact = journal.get(f"dataset/{symbol}")
        elif action.operation == "headlines":
            artifact = acquire_news(
                journal, engine.config, lambda: engine.broker, datetime.now(UTC)
            )
        elif action.operation == "research":
            engine.research()
            artifact = journal.get("research")
        elif action.operation == "train":
            artifact = train(
                engine.root, journal, engine.config, directory, datetime.now(UTC)
            )
        elif action.operation == "preview":
            engine.preview(symbol)
        elif action.operation == "qualify":
            journal.append("qualification", engine.qualification())
        elif action.operation == "start":
            engine.start()
        elif action.operation == "cycle":
            engine.cycle(symbol)
        elif action.operation == "reconcile":
            engine.reconcile()
        elif action.operation == "record-session":
            engine.record_session()
        elif action.operation == "campaign":
            artifact = engine.campaign()
        elif action.operation == "cancel":
            engine.cancel()
        elif action.operation == "stop":
            journal.stop()
    journal.set("last_action", action.operation, kind="operation_complete")
    journal.set("last_error", None, kind="operation_success")
    return PaperResult(
        status=engine.status(), artifact=artifact, account_digest=account_digest
    )


def _operate(journal: Journal, request: Request) -> PaperResult:
    root = Path(__file__).resolve().parents[2]
    path = Path(request.config)
    if request.offline:
        plan = load_plan(path)
        if (
            request.action.operation != "train"
            or request.config_identity != plan.identity
        ):
            raise FoundryError(
                "study_only", "Local study changed or action refused.", 409
            )
        digest = train(root, journal, plan, path.parent, datetime.now(UTC))
        return PaperResult(status=offline_status(root, journal, plan), artifact=digest)
    config = configuration(path)
    if config.identity != request.config_identity:
        raise FoundryError(
            "paper_identity", "Reload the changed local configuration.", 409
        )
    # The worker admits at most one verb. A check, preview or binding cannot
    # inherit submission authority from another operation in the same journal.
    operation = request.action.operation
    engine = Engine(
        root,
        journal,
        config,
        write=(
            "POST"
            if operation == "cycle"
            else "DELETE" if operation == "cancel" else None
        ),
    )
    return _paper(
        engine, request.action, path.parent, expected_number=request.expected_number
    )


def main() -> int:
    journal: Journal | None = None
    try:
        limits()
        payload = decode(sys.stdin.buffer.read(16_385))
        if (
            not isinstance(payload, dict)
            or not {"state", "action", "config"} <= payload.keys()
        ):
            raise FoundryError("paper_envelope", "Invalid paper worker envelope.")
        request = Request.model_validate(payload, strict=True)
        journal = Journal(Path(request.state))
        with journal.exclusive():
            result = {"result": _operate(journal, request).wire()}
    except FoundryError as exc:
        if journal is not None:
            journal.set("last_error", exc.code, kind="operation_failed")
        result = {
            "error": {"code": exc.code, "detail": exc.detail, "status": exc.status}
        }
    except (
        ValidationError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        OSError,
        sqlite3.Error,
    ) as exc:
        # An owning process boundary: retain the cause class, never vendor/secret
        # payloads. A persisted dispatch remains unresolved until reconciliation.
        result = {
            "error": {
                "code": "paper_contract",
                "detail": (
                    f"Paper operation refused ({type(exc).__name__}); "
                    "inspect the runbook and reconcile persisted intent."
                ),
                "status": 422,
            }
        }
    finally:
        if journal is not None:
            journal.close()
    sys.stdout.buffer.write(encode(result, 65_536))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
