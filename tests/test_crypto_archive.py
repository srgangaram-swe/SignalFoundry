"""Prices are archived on the side. A broken archive must never hold up a sale."""

import argparse
import os
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading import crypto_runner
from signal_foundry.trading.crypto_runner import Ledger
from tests.test_crypto_desk import approval
from tests.test_crypto_runner import OWNER, START, world  # noqa: F401


@pytest.fixture
def warned():
    return []


@pytest.fixture
def archive(tmp_path, warned):
    return desk.Archive(tmp_path / "quotes.sqlite", warned.append)


def kept(tmp_path):
    with closing(sqlite3.connect(tmp_path / "quotes.sqlite")) as db:
        return db.execute("SELECT * FROM quote ORDER BY pair, seen, ask").fetchall()


def buy(world):  # noqa: F811
    while len(world.exchange.sent) < 2:
        world.step()
    world.step(3)
    assert any(world.exchange.held.values())


def leave(world):  # noqa: F811
    crypto_runner.ask(world.ledger, OWNER, "exit", world.now)
    world.step(20)
    assert all(world.sold(pair) for pair in world.exchange.held)


def test_each_price_is_kept_once_with_when_it_was_first_seen(
    world, archive, tmp_path, warned  # noqa: F811
):
    view = world.exchange.view(world.ledger.campaign.pairs)
    late = START + timedelta(hours=1)
    archive.add(view, START)
    archive.add(view, late)  # Read again: the first time stands.
    assert archive.finish(5)
    rows = kept(tmp_path)
    assert [row[0] for row in rows] == sorted(view.coins)
    assert {row[4] for row in rows} == {START.isoformat()}
    pair, coin = next(iter(view.coins.items()))
    dark = {p: replace(c, bid=None, ask=None) for p, c in view.coins.items()}
    archive.add(replace(view, coins=dark), late)
    fixed = replace(coin, ask=coin.ask + D("0.01"))
    archive.add(replace(view, coins={pair: fixed}), late)
    assert archive.finish(5)
    assert len(kept(tmp_path)) == len(rows) + 1 and not warned
    assert (tmp_path / "quotes.sqlite").stat().st_mode & 0o077 == 0


def test_a_failed_write_does_not_make_the_file_look_fresh(
    world, archive, tmp_path  # noqa: F811
):
    file = tmp_path / "quotes.sqlite"
    file.write_bytes(b"not a database" * 100)
    os.utime(file, (1, 1))
    archive.add(world.exchange.view(world.ledger.campaign.pairs), START)
    assert not archive.finish(5) and file.stat().st_mtime == 1


def test_every_read_of_the_account_is_archived_when_it_arrives(
    world, archive, tmp_path, monkeypatch  # noqa: F811
):
    paper = desk.Paper(clock=lambda: world.now, archive=archive)

    class Web:
        def view(self, pairs):
            world.now += timedelta(seconds=4)  # A slow answer.
            return world.exchange.view(pairs)

    monkeypatch.setattr(paper, "_web", Web)
    began = world.now
    paper.view(world.ledger.campaign.pairs)
    assert archive.finish(5)
    seen = {row[4] for row in kept(tmp_path)}
    assert seen == {(began + timedelta(seconds=4)).isoformat()}


def connected(world, archive):  # noqa: F811
    real = world.exchange.view

    def view(pairs):
        answer = real(pairs)
        archive.add(answer, world.now)
        return answer

    world.exchange.view = view


def test_no_thread_for_the_archive_does_not_stop_an_exit(
    world, archive, monkeypatch  # noqa: F811
):
    """After a restart the owner's exit must go through without the archive."""
    connected(world, archive)

    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    buy(world)
    world.restart()
    leave(world)
    assert archive.lost and not archive.finish(0.01)


def command(action, tmp_path, **kwargs):
    return argparse.Namespace(action=action, root=".", by="owner", **kwargs)


def test_the_archive_is_made_only_without_a_given_connection(
    world, tmp_path, monkeypatch  # noqa: F811
):
    class Hook:
        calls = 0

        def __bool__(self):
            return False

        def __call__(self, ledger):
            self.calls += 1
            return world.exchange

    monkeypatch.setattr(desk, "_now", lambda: START)
    monkeypatch.setattr(desk, "code_identity", lambda root: "c" * 64)
    monkeypatch.setattr(desk, "Paper", lambda *a, **k: pytest.fail("the default"))
    folder, hook = tmp_path / "made", Hook()
    args = command("new", tmp_path, approval=approval(tmp_path))
    assert desk.main(args, hook, folder)["created"] and hook.calls == 1


def test_a_campaign_starts_and_says_when_its_first_prices_are_lost(
    world, tmp_path, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(desk, "_now", lambda: START)
    monkeypatch.setattr(desk, "code_identity", lambda root: "c" * 64)
    monkeypatch.setattr(desk.Banner, "send", lambda self, text: None)
    monkeypatch.setattr(
        desk.Paper, "_web", lambda self: SimpleNamespace(view=world.exchange.view)
    )
    args = command("new", tmp_path, approval=approval(tmp_path))
    folder = tmp_path / "good"
    assert desk.main(args, None, folder) == {"created": True}

    def fails(self, rows):
        raise sqlite3.OperationalError

    monkeypatch.setattr(desk.Archive, "_save", fails)
    folder = tmp_path / "bad"
    assert desk.main(args, None, folder) == {"created": True, "prices_archived": False}
    assert Ledger(folder / "ledger.sqlite").state().version == 0


def test_an_archive_that_went_quiet_is_shown_and_told_once(
    world, tmp_path, monkeypatch  # noqa: F811
):
    sent, broken = [], []

    def send(self, text):
        if broken:
            raise OSError
        sent.append(text)

    folder = world.ledger._path.parent
    world.step(3)
    monkeypatch.setattr(desk, "_now", lambda: world.now)
    monkeypatch.setattr(desk.Banner, "send", send)
    file = folder / "quotes.sqlite"

    def look(age, shown, count):
        if age is not None:
            then = world.now.timestamp() - age
            os.utime(file, (then, then))
        seen = desk.main(command("status", tmp_path), folder=folder)
        assert seen["seconds_since_last_archived_price"] == shown
        assert desk.main(command("watch", tmp_path), folder=folder) == {"silent": False}
        assert len(sent) == count

    world.now = START + timedelta(minutes=59)
    world.step()
    look(None, None, 0)  # No file yet, and not an hour into the campaign.
    world.now = START + timedelta(minutes=60)
    world.step()
    look(None, None, 1)
    look(None, None, 1)
    file.touch()
    look(5, None, 1)  # An empty file holds no price.
    file.write_bytes(b"x")
    look(600, 600, 1)
    look(3599, 3599, 1)
    look(4200, 4200, 2)  # The timer slipped past the hour.
    look(90_000, 90_000, 2)
    look(5, 5, 2)
    look(-60, None, 3)  # A time in the future proves nothing.
    look(5, 5, 3)
    file.unlink()
    file.mkdir()
    broken.append(True)
    with pytest.raises(OSError):
        desk.main(command("watch", tmp_path), folder=folder)
    broken.clear()
    look(None, None, 4)  # A message that failed is sent again.
    look(None, None, 4)


def test_an_answer_without_prices_leaves_no_fresh_looking_file(
    world, archive, tmp_path  # noqa: F811
):
    world.exchange.dark = True
    archive.add(world.exchange.view(world.ledger.campaign.pairs), START)
    assert archive.finish(5) and not (tmp_path / "quotes.sqlite").exists()


def test_a_lost_price_is_reported_even_if_no_message_gets_out(
    world, tmp_path  # noqa: F811
):
    def warn(text):
        raise OSError

    (tmp_path / "quotes.sqlite").mkdir()
    archive = desk.Archive(tmp_path / "quotes.sqlite", warn)
    archive.add(world.exchange.view(world.ledger.campaign.pairs), START)
    assert not archive.finish(5) and not archive.finish(5)


def test_a_broken_archive_warns_once_and_trading_goes_on(
    world, tmp_path, warned  # noqa: F811
):
    (tmp_path / "quotes.sqlite").mkdir()  # Nothing can be written here.
    archive = desk.Archive(tmp_path / "quotes.sqlite", warned.append)
    connected(world, archive)
    buy(world)
    leave(world)
    assert not archive.finish(5)
    assert len(warned) == 1 and "not being archived" in warned[0]


def test_a_stuck_archive_holds_up_nothing(world, archive, monkeypatch):  # noqa: F811
    stuck = threading.Event()
    monkeypatch.setattr(archive, "_save", lambda rows: stuck.wait(60))
    monkeypatch.setattr(archive._work, "maxsize", 3)
    connected(world, archive)
    began = time.monotonic()
    buy(world)
    leave(world)
    assert time.monotonic() - began < 30
    assert not archive.finish(0.1)  # Full, so not even that is accepted.
    stuck.set()


def test_a_warning_that_fails_is_tried_again(world, tmp_path):  # noqa: F811
    tries = []

    def warn(text):
        tries.append(text)
        if len(tries) == 1:
            raise OSError

    (tmp_path / "quotes.sqlite").mkdir()
    archive = desk.Archive(tmp_path / "quotes.sqlite", warn)
    view = world.exchange.view(world.ledger.campaign.pairs)
    for _ in range(3):
        archive.add(view, START)
    assert not archive.finish(5) and len(tries) == 2
