"""Schedule one real writer between reads of an invented campaign."""

import argparse
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import get_ident
from unittest.mock import patch

from signal_foundry.boundary import FoundryError
from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading.crypto_runner import ask
from tests.test_crypto_desk import approval
from tests.test_crypto_runner import OWNER, World

TRANSITIONS = ("fill", "absent", "late", "decision")


def local_report(folder, now):
    def offline(*args):
        raise AssertionError("Status tried to reach an account or send a message")

    with (
        patch.object(desk, "_now", return_value=now),
        patch.object(desk, "Banner", side_effect=offline),
    ):
        return desk.main(argparse.Namespace(action="status"), offline, folder)


def prepare(world, action):
    if action == "decision":
        ask(world.ledger, OWNER, "pause", world.now)
        # The writer saves Monday's decision. Inspect it on Tuesday.
        return world.now + timedelta(days=1)
    if action == "fill":
        world.step()
    elif action in ("absent", "late"):
        world.exchange.lose = "before"
        world.step(3)
        world.now += timedelta(seconds=124)
        if action == "late":
            world.step()
            world.exchange.arrive(world.exchange.sent[0])
            world.exchange.lose = None
    else:
        raise ValueError(action)
    return world.now


def read_during_step(folder, action, query):
    """Commit just before a chosen SELECT. WAL allows a concurrent commit."""
    world = World(folder)
    now = prepare(world, action)
    assert world.rows("PRAGMA journal_mode=WAL") == [("wal",)]
    before = local_report(folder, now)
    reader, original, queries = get_ident(), sqlite3.connect, []

    class Reader(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql.lstrip().upper().startswith("SELECT "):
                queries.append(sql)
                if len(queries) == query:
                    writer.submit(world.step).result(timeout=15)
            return super().execute(sql, *args, **kwargs)

    def connect(*args, **kwargs):
        if get_ident() == reader:
            kwargs["factory"] = Reader
        return original(*args, **kwargs)

    with (
        ThreadPoolExecutor(max_workers=1) as writer,
        patch.object(sqlite3, "connect", connect),
    ):
        during = local_report(folder, now)
    after = local_report(folder, now)
    assert len(queries) == 6 and 1 <= query <= len(queries)
    assert before != after
    return before, during, after


def handover(folder):
    """A new campaign takes the path after the first reader opens it."""
    world = World(folder)
    now = world.now + timedelta(days=44)
    signed = approval(folder, capital=420, start=str(now.date()))
    new = desk.new(folder, signed, world.exchange, "c" * 64, now)
    assert new.campaign != world.ledger.campaign
    assert local_report(folder, now)["started_with"] == 420
    try:
        desk.status(world.ledger, now)
    except FoundryError as exc:
        if exc.code != "crypto_ledger":
            raise
        return "refused"
    return "accepted"
