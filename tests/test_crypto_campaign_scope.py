"""One approval cannot run twice, whichever checkout starts the command."""

import argparse
import os
import pwd
from datetime import timedelta
from pathlib import Path

import pytest

from signal_foundry.boundary import FoundryError
from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading.crypto_runner import Ledger, Runner, ask
from tests.test_crypto_runner import OWNER, START, World


@pytest.mark.parametrize("asked", ["pause", "freeze", "exit"])
def test_a_hold_applies_from_every_checkout(tmp_path, asked, monkeypatch):
    template = tmp_path / "template"
    template.mkdir(mode=0o700)
    world = World(template)
    plan = world.ledger.campaign
    approval = tmp_path / "approval.json"
    approval.write_text(plan.model_dump_json())
    approval.chmod(0o600)
    monkeypatch.setattr(desk, "code_identity", lambda root: plan.code)
    monkeypatch.setattr(desk, "_now", lambda: START)
    home = tmp_path / "home"

    def do(checkout):
        args = argparse.Namespace(
            action="new", approval=approval, by=None, root=tmp_path / checkout
        )
        return desk.main(args, lambda ledger: world.exchange, home)

    do("first")
    ask(Ledger(home / "ledger.sqlite"), OWNER, asked, START)
    with pytest.raises(FoundryError, match="crypto_active|crypto_used"):
        do("second")

    def build(ledger):
        return Runner(ledger, world.exchange, world, world, world, lambda: world.now)

    def delay(seconds):
        world.now += timedelta(seconds=seconds)

    desk.run(home, plan.code, build, sleep=delay, steps=10)
    assert asked in Ledger(home / "ledger.sqlite").state().holds.reasons
    assert world.exchange.sent == []


def test_the_folder_does_not_depend_on_the_checkout_and_cannot_be_chosen():
    login = Path(pwd.getpwuid(os.getuid()).pw_dir)
    assert desk.HOME.is_absolute()
    assert desk.HOME == login / ".signal-foundry" / "crypto-paper"
    parser = argparse.ArgumentParser()
    desk.add(parser.add_subparsers())
    with pytest.raises(SystemExit):
        parser.parse_args(["crypto-paper", "run", "--folder", "elsewhere"])
