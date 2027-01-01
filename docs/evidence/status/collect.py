"""Run from the project root as a module. Use invented temporary ledgers only."""

import argparse
import hashlib
import json
import platform
import sqlite3
import sys
import tracemalloc
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from signal_foundry.trading import crypto_desk, crypto_runner
from tests import crypto_status_scenarios as scenarios
from tests.test_crypto_runner import World


def outcomes():
    rows = {}
    for action in scenarios.TRANSITIONS:
        rows[action] = []
        for query in range(1, 7):
            with TemporaryDirectory() as folder:
                before, report, after = scenarios.read_during_step(
                    Path(folder), action, query
                )
                result = "mixed"
                if report == before:
                    result = "before"
                elif report == after:
                    result = "after"
                rows[action].append(result)
    with TemporaryDirectory() as folder:
        return {"before_select": rows, "stale_reader": scenarios.handover(Path(folder))}


def history(folder, count):
    """Scale the missing-order count, keeping the same state and latest decision."""
    world = World(folder)
    now = scenarios.prepare(world, "absent")
    world.step()
    with closing(sqlite3.connect(folder / "ledger.sqlite")) as db, db:
        db.executemany(
            """INSERT INTO orders
            (client, at, week, pair, side, quantity, limit_price,
             leaving, expires, result)
            SELECT ?, at, week, pair, side, quantity, limit_price,
                   leaving, expires, result
            FROM orders WHERE number=1""",
            ((f"invented-{i}",) for i in range(1, count)),
        )

    def read():
        report = crypto_desk.status(world.ledger, now)
        if report["orders_never_found"] != count:
            raise ValueError("Unexpected order count")

    for _ in range(3):
        read()
    elapsed = []
    for _ in range(31):
        start = perf_counter_ns()
        read()
        elapsed.append(perf_counter_ns() - start)
    tracemalloc.start()
    try:
        read()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"absent": count, "elapsed_ns": elapsed, "python_peak_bytes": peak}


def main():
    if not __debug__:
        raise SystemExit("Use a Python interpreter with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    result = {
        "sha256": {
            Path(mod.__file__)
            .name: hashlib.sha256(Path(mod.__file__).read_bytes())
            .hexdigest()
            for mod in (crypto_runner, crypto_desk, scenarios)
        },
        "environment": [
            sys.platform,
            platform.machine(),
            platform.python_version(),
            sqlite3.sqlite_version,
        ],
    }
    if args.timing:
        result["samples"] = []
        for count in (1, 10000):
            with TemporaryDirectory() as folder:
                result["samples"].append(history(Path(folder), count))
    else:
        result.update(outcomes())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
