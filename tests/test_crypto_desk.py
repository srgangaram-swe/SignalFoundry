"""Commands, the lock and the Mac checks, without an account or a real message."""

import argparse
import json
import signal
import subprocess
import sys
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from signal_foundry import cli
from signal_foundry.boundary import FoundryError
from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading import crypto_runner
from signal_foundry.trading.crypto_book import Fill, Order, Unavailable
from signal_foundry.trading.crypto_runner import Ledger
from tests.test_crypto_runner import COINS, OWNER, START, World


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(crypto_runner, "_SYNC", 0)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def approval(folder, **change):
    record = {
        "account": "a" * 64,
        "code": "c" * 64,
        "approved": "invented",
        "year": 2027,
        "coins": COINS,
        "start": "2027-01-11",
        "days": 42,
        "capital": 500,
        "loss_pct": 15,
        **change,
    }
    path = folder / "approval.json"
    path.write_text(json.dumps(record))
    return path


def test_new_needs_a_matching_approval_and_a_readable_empty_account(tmp_path, world):
    folder, broker = tmp_path / "campaign", world.exchange

    def start(code="c" * 64, now=START, **change):
        return desk.new(folder, approval(tmp_path, **change), broker, code, now)

    with pytest.raises(FoundryError, match="crypto_code"):
        start(code="d" * 64)
    with pytest.raises(FoundryError, match="crypto_dates"):
        start(now=START + timedelta(days=60))
    broker.down = True
    with pytest.raises(FoundryError, match="crypto_start"):
        start()
    broker.down = False
    assert start().campaign.coins == COINS
    assert (folder / "ledger.sqlite").stat().st_mode & 0o777 == 0o600
    with pytest.raises(FoundryError, match="crypto_active"):
        start()


def test_a_campaign_follows_only_a_finished_one_and_an_approval_works_once(
    tmp_path, world
):
    folder, code = tmp_path / "campaign", "c" * 64

    def start(now, **change):
        path = approval(tmp_path, **change)
        return desk.new(folder, path, world.exchange, code, now)

    first = start(START)
    lost = Order("one", "AAA/USD", "buy", D(1), D(1))
    first.claim(first.state(), lost, START.date(), False, START, START)
    crypto_runner.ask(first, OWNER, "exit", START)
    with pytest.raises(FoundryError, match="crypto_active"):
        start(START, days=41)
    first.settle(first.state(), [(first.waiting(), None)], START)
    with pytest.raises(FoundryError, match="crypto_active"):
        start(START + timedelta(hours=2), days=41)  # It could still arrive.
    later = START + timedelta(days=2)
    with pytest.raises(FoundryError, match="crypto_used"):
        start(later)
    world.exchange.held["AAA/USD"] = D("0.001")  # Worth ten cents, unexplained.
    with pytest.raises(FoundryError, match="crypto_unsettled"):
        start(later, days=41)
    world.exchange.held["AAA/USD"] = D(0)
    find = world.exchange.find
    late = Fill(lost, True, D(0), D(0), "late")
    world.exchange.find = lambda client: late if client == "one" else find(client)
    with pytest.raises(FoundryError, match="crypto_unsettled"):
        start(later, days=41)  # The first campaign must record it first.
    world.exchange.find = find
    second = start(later, days=41)
    assert second.state().holds.reasons == {"restart"}
    crypto_runner.ask(second, OWNER, "freeze", later)
    with pytest.raises(FoundryError, match="crypto_used"):
        start(later)
    assert len(list(folder.glob("ledger*.sqlite"))) == 2


def test_run_locks_reconciles_first_and_refuses_other_code(world, tmp_path):
    seen, waits = [], []

    def build(ledger):
        with pytest.raises(FoundryError, match="crypto_running"):
            desk.run(tmp_path, "c" * 64, build, steps=1)
        return world.runner

    def sleep(seconds):
        seen.append(world.holds)
        waits.append(seconds)
        world.now += timedelta(seconds=seconds)

    desk.run(tmp_path, "c" * 64, build, sleep=sleep, steps=20)
    assert world.exchange.sent and all(0 < w <= 60 for w in waits)
    with world.runner.ledger._open() as db:
        kinds = db.execute("SELECT kind, detail FROM event ORDER BY number").fetchall()
    assert ("lifted", "restart") in kinds
    with pytest.raises(FoundryError, match="crypto_code"):
        desk.run(tmp_path, "d" * 64, build, steps=1)


def test_a_ledger_must_be_there_and_private(tmp_path, world):
    with pytest.raises(FoundryError):
        Ledger(tmp_path / "nothing.sqlite")
    (tmp_path / "ledger.sqlite").chmod(0o644)
    with pytest.raises(FoundryError):
        Ledger(tmp_path / "ledger.sqlite")


def test_status_and_watch(world):
    assert desk.status(world.ledger, world.now)["seconds_since_last_step"] is None
    world.step(30)
    found = desk.status(world.ledger, world.now)
    assert found["held"] == ["AAA/USD", "BBB/USD"] and found["holds"] == []
    assert world.ledger.campaign.account not in json.dumps(found)
    assert not desk.watch(world.ledger, world, world.now)
    assert desk.watch(world.ledger, world, world.now + timedelta(minutes=12))
    assert "stopped responding" in world.messages[-1]
    world.exchange.dark = True
    world.step(70)
    assert desk.watch(world.ledger, world, world.now)
    assert "no usable price" in world.messages[-1]


def test_a_hold_added_after_the_claim_still_stops_the_order(world):
    paper = desk.Paper(world.ledger, clock=lambda: world.now)
    world.step(10)
    for side in ("buy", "sell"):
        order = Order(side, "AAA/USD", side, D(1), D(1))
        state, end = world.ledger.state(), world.now + timedelta(seconds=9)
        week = START.date()
        world.ledger.claim(state, order, week, False, world.now, end)
        assert not paper._stopped(order)
        crypto_runner.ask(world.ledger, OWNER, "pause", world.now)
        assert paper._stopped(order) == (side == "buy")
        if side == "buy":
            crypto_runner.ask(world.ledger, OWNER, "resume", world.now)
            ticket = world.ledger.waiting()
            world.ledger.settle(world.ledger.state(), [(ticket, None)], world.now)
    crypto_runner.ask(world.ledger, OWNER, "freeze", world.now)
    assert paper._stopped(order)


def test_commands_from_another_process(world, tmp_path, monkeypatch):
    def do(action, by="owner"):
        args = argparse.Namespace(action=action, approval=None, by=by, root=tmp_path)
        return desk.main(args, lambda ledger: world.exchange, tmp_path)

    assert do("pause", "desk-a") == {"holds": ["pause", "restart"]}
    with pytest.raises(FoundryError):
        do("resume", "desk-b")
    assert do("resume") == {"holds": ["restart"]}
    assert do("exit") == {"holds": ["exit", "restart"]}
    assert do("status")["holds"] == ["exit", "restart"]
    with pytest.raises(FoundryError, match="crypto_party"):
        do("pause", "a b")
    with pytest.raises(FoundryError, match="crypto_party"):
        do("resume", None)
    with pytest.raises(FoundryError, match="crypto_approval"):
        do("new")
    sent = []
    monkeypatch.setattr(desk.Banner, "send", lambda self, text: sent.append(text))
    assert do("watch") == {"silent": True} and len(sent) == 1


def test_new_and_run_use_this_code(world, tmp_path, monkeypatch):
    folder = tmp_path / "made"
    monkeypatch.setattr(desk, "code_identity", lambda root: "c" * 64)
    monkeypatch.setattr(desk, "_now", lambda: START)
    monkeypatch.setattr(desk, "Mac", lambda: "mac")
    args = argparse.Namespace(
        action="new", approval=approval(tmp_path), by="owner", root="."
    )
    assert desk.main(args, lambda ledger: world.exchange, folder) == {"created": True}
    made = []
    monkeypatch.setattr(desk, "run", lambda f, code, build: made.append(build))
    args.action = "run"
    assert desk.main(args, lambda ledger: world.exchange, folder) is None
    assert made[0](Ledger(folder / "ledger.sqlite")).machine == "mac"


def test_a_busy_ledger_is_reported(world, monkeypatch):
    def busy(*args, **kwargs):
        raise crypto_runner.Changed

    monkeypatch.setattr(Ledger, "save", busy)
    with pytest.raises(FoundryError, match="control_busy"):
        crypto_runner.ask(
            world.ledger, crypto_runner.Party(role="owner", name="o"), "pause", START
        )


def test_the_power_reading(monkeypatch):
    calls = []

    def popen(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(desk.subprocess, "Popen", popen)
    mac = desk.Mac()
    assert calls[0][0] == "/usr/bin/caffeinate" and "-w" in calls[0]
    output = b"Now drawing from 'AC Power'"
    monkeypatch.setattr(
        desk.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=output)
    )
    reading = mac.reading(START, timedelta(0))
    assert reading.mains_power and reading.sleep_blocked and reading.online
    assert not mac.reading(START, None).online

    def late(*args, **kwargs):
        raise subprocess.TimeoutExpired("pmset", 5)

    monkeypatch.setattr(desk.subprocess, "run", late)
    assert not mac.reading(START, timedelta(0)).mains_power


def test_a_message_is_data_not_script(monkeypatch):
    seen = []
    monkeypatch.setattr(desk.subprocess, "run", lambda c, **k: seen.append((c, k)))
    text = '" & do shell script "ls'
    desk.Banner().send(text)
    command, options = seen[0]
    assert text not in command[2] and command[3] == text and options["check"]


def test_each_call_gets_its_own_connection_with_the_same_keys(monkeypatch):
    made, read = [], []

    def keys():
        read.append(1)
        if len(read) == 1:
            raise FoundryError("credentials_unavailable", "Locked.")
        return "keys"

    monkeypatch.setattr(desk, "credentials", keys)

    def transport(reserve, keys, **bound):
        reserve()
        assert keys == "keys"
        made.append(bound)
        raise Unavailable

    paper = desk.Paper(transport=transport)
    order = Order("one", "AAA/USD", "buy", 1, 1)
    with pytest.raises(Unavailable):
        paper.find("one")  # The Keychain was locked.
    for call in (
        lambda: paper.view(("AAA/USD",)),
        lambda: paper.find("one"),
        lambda: paper.submit(order, lambda: None),
        lambda: paper.cancel("id"),
    ):
        with pytest.raises(Unavailable):
            call()
    assert made[0] == made[1] == {} and len(read) == 2
    assert made[2]["intent"] is order and made[2]["stopped"]() is True
    assert made[3]["cancel_id"] == "id"


def test_crumbs_and_another_account_do_not_block_a_start(tmp_path, world, monkeypatch):
    folder, code = tmp_path / "campaign", "c" * 64
    world.exchange.held["AAA/USD"] = D("0.001")
    ledger = desk.new(folder, approval(tmp_path), world.exchange, code, START)
    assert ledger.state().coins["AAA/USD"].quantity == "0.001"
    crypto_runner.ask(ledger, OWNER, "freeze", START)
    world.exchange.held["AAA/USD"] = D(0)
    view = world.exchange.view
    world.exchange.view = lambda pairs: replace(view(pairs), account="b" * 64)
    path = approval(tmp_path, account="b" * 64)
    assert desk.new(folder, path, world.exchange, code, START).state().version == 0


def test_the_system_ends_a_step_that_hangs(tmp_path):
    """A stuck connection must not keep the loss limit from being checked."""
    World(tmp_path)
    program = f"""
import time
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, UTC
from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading.crypto_runner import Ledger
folder = Path({str(tmp_path)!r})
desk.STEP_LIMIT = 1
runner = SimpleNamespace(clock=lambda: datetime.now(UTC), step=lambda: time.sleep(30))
code = Ledger(folder / "ledger.sqlite").campaign.code
desk.run(folder, code, lambda ledger: runner)
"""
    ended = subprocess.run([sys.executable, "-B", "-c", program], timeout=20)
    assert ended.returncode == -signal.SIGALRM


def test_the_command_line_reaches_it_and_nothing_else_mixes_in(
    world, tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr(desk.main, "__defaults__", (desk.Paper, tmp_path))
    base = ["crypto-paper", "status"]
    assert cli.main(base) == 0
    assert json.loads(capsys.readouterr().out)["started_with"] == 500
    assert cli.main(["--paper-config", "x", *base]) != 0
