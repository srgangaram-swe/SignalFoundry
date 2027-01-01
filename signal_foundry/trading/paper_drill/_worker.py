"""One fixed phase of the offline paper rehearsal. Never a service operation."""

from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import closing
from decimal import Decimal
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from signal_foundry.boundary import FoundryError, encode, private_directory
from signal_foundry.trading.alpaca import Alpaca
from signal_foundry.trading.engine import Engine
from signal_foundry.trading.market import cached
from signal_foundry.trading.models import Account, Intent, Order
from signal_foundry.trading.paper_drill import PREFIX, Balance
from signal_foundry.trading.paper_drill._venue import BUY, PROFILE, SELL, Venue
from signal_foundry.trading.store import Journal
from signal_foundry.worker import limits

ROOT = Path(__file__).resolve().parents[3]


class DrillJournal(Journal):
    """Keep rehearsal databases distinct from every operational paper journal."""

    database_name = "simulation.sqlite"


def _offline(event: str, args: tuple[object, ...]) -> None:
    """Catch accidental socket or Keychain subprocess use in this child only."""
    if event.startswith(("socket.", "subprocess.")) or event in {
        "os.exec",
        "os.posix_spawn",
        "os.system",
    }:
        raise FoundryError("drill_offline", "External operations are unavailable.")


def _refusal(action: Callable[[], object], expected: str) -> str:
    try:
        action()
    except FoundryError as exc:
        if exc.code != expected:
            raise
        return exc.code
    raise FoundryError("drill_admission", "Expected a refusal during simulation.")


def _gate(directory: Path, venue: Venue, begin: bool) -> str:
    # Exercise the actual qualification gate, then the persistent stop. This
    # separate negative fixture has no dossier, baseline or submit permission.
    profile = PROFILE.model_copy(update={"enabled": True})
    with closing(DrillJournal(directory / "gate")) as gate, gate.exclusive():
        engine = Engine(ROOT, gate, profile, Alpaca(venue))
        if begin:
            engine.initialize()
        code = _refusal(
            lambda: engine.cycle("DEMO"),
            "resource_unavailable" if begin else "paper_disabled",
        )
        if (
            gate.order_keys()
            or gate.get("baseline")
            or gate.get("qualification_identity")
        ):
            raise FoundryError("drill_admission", "Unqualified state changed.")
        gate.stop()
        return code


def _simulate(client: Journal, venue: Venue, intent: Intent) -> None:
    """Replay a predetermined pending order, outside strategy admission.

    The fixture row lacks the authorization timestamps required by HTTPS.
    Consume it exactly once before the local adapter receives the request.
    """
    key = "order/" + intent.client_order_id
    if client.get(key) is not None:
        raise FoundryError("drill_repeat", "Cannot replace a saved intent.")
    pending: dict[str, object] = {
        "intent": intent.wire(),
        "order": None,
        "fixture_only": True,
    }
    client.set(key, pending, kind="simulated_intent")
    client.set("state", "reconciliation_required", kind="state")
    client.claim_submission(key, pending)
    receipt = Alpaca(venue).submit(intent)
    client.set(key, {**pending, "order": receipt.wire()}, kind="simulated_receipt")


def _begin(engine: Engine, venue: Venue, unqualified: str) -> dict[str, object]:
    engine.initialize()
    engine.market()
    snapshot = cached(engine.journal, PROFILE).snapshot
    if snapshot is None or any(not row.quote or not row.trade for row in snapshot.rows):
        raise FoundryError("drill_market", "Incomplete simulated feed.")
    venue.stale_clock = True
    stale = _refusal(engine.probe, "market_clock")
    preflight = _refusal(lambda: engine.preflight("DEMO"), "market_session")
    venue.stale_clock = False
    baseline = engine.account()
    engine.journal.set("baseline", baseline.wire(), kind="simulated_baseline")
    lost = _refusal(lambda: _simulate(engine.journal, venue, BUY), "provider_uncertain")
    return {
        "observed_symbols": len(snapshot.rows),
        "stale_clock": stale,
        "stale_preflight": preflight,
        "unqualified_cycle": unqualified,
        "acknowledgment": lost,
    }


def _balance(
    engine: Engine, intent: Intent, opening_cash: Decimal, fills: tuple[str, ...]
) -> Balance:
    """Check exact cash and inventory twice, beyond the engine's penny tolerance."""
    # Each reference execution is one share. Compute the total independently
    # of the cumulative quantities and average prices supplied by the venue.
    value = sum(map(Decimal, fills), Decimal(0))
    cash = opening_cash - value if intent == BUY else opening_cash + value
    expected = {"DEMO": Decimal(len(fills))} if intent == BUY else {}
    for _ in range(2):
        account = engine.reconcile()
        held = {p.symbol: p.quantity for p in account.positions}
        if account.cash != cash or expected != held:
            raise FoundryError("drill_balance", "Exact simulated balance mismatch.")
    row = engine.journal.get("order/" + intent.client_order_id)
    order = Order.model_validate(row["order"])
    if order.filled_quantity != len(fills) or order.average_price != value / len(fills):
        raise FoundryError("drill_fills", "Unexpected simulated execution history.")
    return Balance.model_validate(
        {
            "side": order.intent.side,
            "state": order.state,
            "cumulative_shares": order.filled_quantity,
            "average_usd": order.average_price,
            "cash_usd": account.cash,
            "held_shares": held.get("DEMO", Decimal(0)),
        }
    )


def _recover(engine: Engine, venue: Venue, stopped: str) -> dict[str, object]:
    engine.bound()
    client = engine.journal
    key = "order/" + BUY.client_order_id
    pending = client.get(key)
    if (
        venue.stage != "unconfirmed"
        or not isinstance(pending, dict)
        or pending["order"] is not None
        or pending.get("dispatch_started") is not True
    ):
        raise FoundryError("drill_receipt", "Lost acknowledgment was not preserved.")
    missing = _refusal(engine.reconcile, "submission_unknown")
    if client.get(key) != pending or client.get("state") != "reconciliation_required":
        raise FoundryError("drill_receipt", "Missing lookup changed a pending order.")
    duplicate = _refusal(
        lambda: client.claim_submission(key, pending), "dispatch_conflict"
    )
    start = Account.model_validate(client.get("baseline")).cash
    venue.log.set("stage", "partial", kind="simulated_visible")
    partial = _balance(engine, BUY, start, ("24.98",))
    venue.log.set("stage", "filled", kind="simulated_fill")
    filled = _balance(engine, BUY, start, ("24.98", "25.00"))
    _simulate(client, venue, SELL)
    sold = _balance(engine, SELL, filled.cash_usd, ("24.97", "24.97"))
    client.stop()
    client.verify()
    venue.log.verify()
    status = engine.status(details=False)
    return {
        "stopped_cycle": stopped,
        "missing_lookup": missing,
        "duplicate_claim": duplicate,
        "simulated_dispatches": sum(
            e["kind"] == "dispatch_started" for e in client.audit()["events"]
        ),
        "simulated_acceptances": sum(
            e["kind"] == "simulated_acceptance" for e in venue.log.audit()["events"]
        ),
        "starting_cash_usd": str(start),
        "balances": (partial.wire(), filled.wire(), sold.wire()),
        "paper_sessions_added": status.paper_sessions,
        "live_authorized": status.live_authorized,
    }


def phase(directory: Path, operation: str) -> dict[str, object]:
    if not directory.name.startswith(PREFIX) or operation not in {"begin", "recover"}:
        raise FoundryError("drill_invocation", "Use the isolated paper drill command.")
    private_directory(directory, create=True)
    if operation == "begin" and any(directory.iterdir()):
        raise FoundryError("drill_used", "A simulation cannot reuse a directory.")
    with (
        closing(DrillJournal(directory / "client")) as client,
        client.exclusive(),
        closing(DrillJournal(directory / "venue")) as log,
    ):
        venue = Venue(log)
        result = _gate(directory, venue, operation == "begin")
        engine = Engine(ROOT, client, PROFILE, Alpaca(venue))
        if operation == "begin":
            return _begin(engine, venue, result)
        return _recover(engine, venue, result)


if __name__ == "__main__":
    sys.addaudithook(_offline)
    limits()
    if not sys.flags.isolated or len(sys.argv) != 2:
        raise SystemExit(2)
    sys.stdout.buffer.write(encode(phase(Path.cwd(), sys.argv[1]), 4096))
