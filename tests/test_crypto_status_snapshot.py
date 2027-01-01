"""A local status result must agree with one committed view."""

import json
import sqlite3
from contextlib import closing
from datetime import timedelta

import pytest

from signal_foundry.boundary import FoundryError
from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading.crypto_runner import Ledger
from tests.crypto_status_scenarios import (
    TRANSITIONS,
    handover,
    local_report,
    read_during_step,
)
from tests.test_crypto_runner import World


@pytest.mark.parametrize("action", TRANSITIONS)
@pytest.mark.parametrize("query", range(1, 7))
def test_one_commit_across_the_whole_report(tmp_path, action, query):
    before, during, after = read_during_step(tmp_path, action, query)
    # The initial campaign lookup is separate. The second SELECT pins the view.
    assert during == (after if query <= 2 else before)
    if action == "decision":
        assert before["holds"] == ["pause", "restart"]
        assert before["last_decision"] is None and before["missed_this_week"]
        assert after["holds"] == ["pause"]
        assert after["last_decision"] == "2027-01-11" and not after["missed_this_week"]
    elif action == "absent":
        assert before["order_waiting"] and not after["order_waiting"]
        assert before["orders_never_found"] == 0 and after["orders_never_found"] == 1
    else:
        assert before["held"] == [] and after["held"] == ["AAA/USD"]
        assert before["order_waiting"] == (action == "fill")
        assert before["orders_never_found"] == int(action == "late")
        assert not after["order_waiting"] and not after["orders_never_found"]


def test_default_journal_releases_a_waiting_writer(tmp_path, monkeypatch):
    world = World(tmp_path)
    before = desk.status(world.ledger, world.now)
    read_week = Ledger._week
    with closing(sqlite3.connect(tmp_path / "ledger.sqlite", timeout=0)) as writer:
        assert writer.execute("PRAGMA journal_mode").fetchone() == ("delete",)

        def contend(db):
            writer.execute("BEGIN IMMEDIATE")
            writer.execute(
                "INSERT INTO event(at, kind, detail) VALUES(?,?,?)",
                (world.now.isoformat(), "check", "invented"),
            )
            with pytest.raises(sqlite3.OperationalError) as busy:
                writer.commit()
            assert busy.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            assert writer.in_transaction
            return read_week(db)

        monkeypatch.setattr(Ledger, "_week", staticmethod(contend))
        assert desk.status(world.ledger, world.now) == before
        writer.commit()
    assert world.rows("SELECT kind FROM event") == [("check",)]


def test_old_reader_rejects_a_successor(tmp_path):
    assert handover(tmp_path) == "refused"


def test_local_report_preserves_every_file_and_the_cli_shape(tmp_path):
    world = World(tmp_path)
    world.step()
    ledger = tmp_path / "ledger.sqlite"
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.iterdir()}
    assert ledger in before
    now = world.now + timedelta(seconds=7)
    result = local_report(tmp_path, now)
    assert result == desk.status(world.ledger, now) | {
        "seconds_since_last_archived_price": None
    }
    assert result.keys() == {
        "campaign",
        "ends",
        "holds",
        "seconds_since_last_step",
        "last_valued",
        "started_with",
        "value",
        "highest",
        "change_pct",
        "held",
        "ended",
        "missed_this_week",
        "last_decision",
        "order_waiting",
        "orders_never_found",
        "seconds_since_last_archived_price",
    }
    assert before == {
        p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.iterdir()
    }


@pytest.mark.parametrize("statement", ["DELETE FROM campaign", "DELETE FROM state"])
def test_no_partial_report_or_stranded_lock(tmp_path, statement):
    world = World(tmp_path)
    with closing(sqlite3.connect(tmp_path / "ledger.sqlite", timeout=0)) as db:
        with db:
            db.execute(statement)
        with pytest.raises(FoundryError, match="crypto_ledger"):
            desk.status(world.ledger, world.now)
        db.execute("BEGIN EXCLUSIVE")
        db.rollback()


def test_unreadable_or_missing_ledger_stays_unavailable(tmp_path):
    world = World(tmp_path)
    path = tmp_path / "ledger.sqlite"
    path.write_bytes(b"invalid database" * 40)
    with pytest.raises(sqlite3.DatabaseError):
        local_report(tmp_path, world.now)
    path.unlink()
    with pytest.raises(FoundryError, match="crypto_ledger"):
        local_report(tmp_path, world.now)
    with pytest.raises(FoundryError, match="crypto_ledger"):
        desk.status(world.ledger, world.now)
    assert not path.exists()


@pytest.mark.parametrize("change", ["readable", "directory", "symlink", "alias"])
def test_a_private_reader_rechecks_the_path(tmp_path, change):
    world = World(tmp_path)
    path = tmp_path / "ledger.sqlite"
    other = tmp_path / "alias"
    if change == "readable":
        path.chmod(0o644)
    elif change == "directory":
        tmp_path.chmod(0o750)
    elif change == "symlink":
        path.rename(other)
        path.symlink_to(other)
    else:
        other.hardlink_to(path)
    with pytest.raises(FoundryError, match="crypto_ledger"):
        desk.status(world.ledger, world.now)
    with pytest.raises(FoundryError, match="crypto_ledger"):
        local_report(tmp_path, world.now)
    if change == "directory":
        tmp_path.chmod(0o700)
        assert local_report(tmp_path, world.now)["started_with"] == 500


def test_a_second_change_during_the_read_refuses_the_result(tmp_path, monkeypatch):
    world = World(tmp_path)
    path = tmp_path / "ledger.sqlite"
    original = Ledger._week

    def change(db):
        path.chmod(0o644)
        return original(db)

    monkeypatch.setattr(Ledger, "_week", staticmethod(change))
    with pytest.raises(FoundryError, match="crypto_ledger"):
        desk.status(world.ledger, world.now)


@pytest.mark.parametrize(
    "field, text",
    [
        ("total", "NaN"),
        ("total", "1e999999999"),
        ("total", "1" * 41),
        ("total", "0." + "0" * 45),
        ("high", "Infinity"),
        ("high", "499"),
        ("quantity", "-1"),
        ("quantity", "sNaN"),
        ("coins", None),
    ],
)
def test_damaged_amounts_do_not_become_public_numbers(tmp_path, field, text):
    world = World(tmp_path)
    state = world.ledger.state().wire()
    if field == "coins":
        del state["coins"]["AAA/USD"]
    elif field == "quantity":
        state["coins"]["AAA/USD"][field] = text
    else:
        state[field] = text
    with closing(sqlite3.connect(tmp_path / "ledger.sqlite")) as db, db:
        db.execute("UPDATE state SET value=?", (json.dumps(state).encode(),))
    with pytest.raises(FoundryError, match="crypto_ledger"):
        local_report(tmp_path, world.now)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE orders SET result='unrecognized'",
        "UPDATE orders SET quantity='broken'",
        "UPDATE week SET monday='invalid'",
    ],
)
def test_unreadable_decision_or_open_order_cannot_look_clear(tmp_path, statement):
    world = World(tmp_path)
    world.step()
    with closing(sqlite3.connect(tmp_path / "ledger.sqlite")) as db, db:
        assert db.execute(statement).rowcount == 1
    with pytest.raises(FoundryError, match="crypto_ledger"):
        local_report(tmp_path, world.now)


def test_read_is_query_only_and_releases_the_lock_on_failure(tmp_path, monkeypatch):
    world = World(tmp_path)

    def attempt(db):
        assert db.in_transaction
        db.execute("DELETE FROM state")

    monkeypatch.setattr(Ledger, "_week", staticmethod(attempt))
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        desk.status(world.ledger, world.now)
    with closing(sqlite3.connect(tmp_path / "ledger.sqlite", timeout=0)) as db:
        db.execute("BEGIN EXCLUSIVE")
        assert db.execute("SELECT count(*) FROM state").fetchone() == (1,)
        db.rollback()
