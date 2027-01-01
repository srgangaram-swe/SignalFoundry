"""One local identity must select one campaign even across launch environments."""

import argparse
import os
import pwd
from datetime import timedelta
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace

import pytest

from signal_foundry.boundary import FoundryError
from signal_foundry.trading import crypto_desk as original
from tests.test_crypto_runner import World


@pytest.mark.parametrize("alternate", [False, True], ids=["same", "different"])
@pytest.mark.parametrize("stop", ["pause", "freeze", "exit"])
def test_one_local_identity_across_launch_environments(
    tmp_path, monkeypatch, alternate, stop
):
    # Every home and default argument must resolve inside this private fixture.
    home = tmp_path / "login"
    home.mkdir(mode=0o700)
    launch = tmp_path / "launcher"
    launch.mkdir(mode=0o700)
    template = tmp_path / "template"
    template.mkdir(mode=0o700)
    user = os.getuid()
    monkeypatch.setattr(
        pwd, "getpwuid", lambda uid: SimpleNamespace(pw_uid=user, pw_dir=str(home))
    )
    world = World(template)
    plan = world.ledger.campaign
    approval = tmp_path / "approval.json"
    approval.write_text(plan.model_dump_json())
    approval.chmod(0o600)

    def session(root):
        monkeypatch.setenv("HOME", str(root))
        spec = spec_from_file_location("desk_probe", original.__file__)
        desk = module_from_spec(spec)
        spec.loader.exec_module(desk)
        assert desk.HOME.resolve().is_relative_to(tmp_path)
        monkeypatch.setattr(desk, "_now", lambda: world.now)
        monkeypatch.setattr(desk, "code_identity", lambda base: plan.code)
        parser = argparse.ArgumentParser()
        desk.add(parser.add_subparsers())

        def command(*args):
            assert os.getuid() == user
            request = parser.parse_args(["crypto-paper", *args])
            request.root = tmp_path
            # Leave the command's own default directory and all controls in place.
            return desk.main(request, connect=lambda _: world.exchange)

        return desk, command

    first, one = session(home)
    assert one("new", "--approval", str(approval)) == {"created": True}
    assert stop in one(stop, "--by", "owner")["holds"]
    second, two = session(launch if alternate else home)
    try:
        two("new", "--approval", str(approval))
    except FoundryError as error:
        assert "crypto_active" in str(error) or "crypto_used" in str(error)
        assert world.exchange.sent == []
        return

    def build(ledger):
        return second.Runner(
            ledger, world.exchange, world, world, world, lambda: world.now
        )

    def delay(seconds):
        world.now += timedelta(seconds=seconds)

    second.run(second.HOME, plan.code, build, sleep=delay, steps=10)
    assert stop in first.Ledger(first.HOME / "ledger.sqlite").state().holds.reasons
    assert not [
        o.side for o in world.exchange.sent
    ], "The original hold must still govern"
    pytest.fail("The same approval was accepted again")
