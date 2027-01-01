"""The approval must name the code that runs, and the newest ledger must be used."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from signal_foundry.boundary import FoundryError, code_identity
from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading.crypto_runner import Ledger
from tests.test_crypto_desk import approval
from tests.test_crypto_runner import START, Exchange, world  # noqa: F401


def test_the_hash_is_of_the_loaded_package():
    loaded = Path(sys.modules["signal_foundry"].__file__).resolve().parents[1]
    assert loaded == desk.RUNNING


def test_a_named_folder_cannot_stand_in_for_the_running_code(tmp_path):
    """An installed copy runs, while --root names another version."""
    other, installed = tmp_path / "other", tmp_path / "installed"
    for place in (other, installed):
        shutil.copytree(
            desk.RUNNING / "signal_foundry",
            place / "signal_foundry",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    with (other / "signal_foundry" / "cli.py").open("a") as file:
        file.write("\n# Another version.\n")
    script = (
        "import argparse, sys; from pathlib import Path\n"
        "from signal_foundry.trading import crypto_desk as desk\n"
        "seen = []\n"
        "desk.run = lambda folder, code, build: seen.append(code)\n"
        "args = argparse.Namespace(action='run', root=Path(sys.argv[1]))\n"
        "desk.main(args, folder=Path('nowhere')); print(seen[0])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(other)],
        cwd=installed,
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == code_identity(installed) != code_identity(other)


def test_other_code_is_refused_before_anything_starts(
    world, tmp_path, monkeypatch  # noqa: F811
):
    folder = tmp_path / "made"
    monkeypatch.setattr(desk, "_now", lambda: START)
    args = argparse.Namespace(action="new", approval=approval(tmp_path), root=".")
    connect = Mock(return_value=world.exchange)
    asked = []
    monkeypatch.setattr(world.exchange, "view", lambda pairs: asked.append(pairs))
    with pytest.raises(FoundryError, match="crypto_code"):
        desk.main(args, connect, folder)
    connect.assert_not_called()
    assert not asked and not folder.exists()


def test_new_requests_one_client_only_after_local_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(desk, "_now", lambda: START)
    folder = tmp_path / "made"
    code = code_identity(desk.RUNNING)
    connect = Mock(return_value=Exchange(lambda: START))
    expired = approval(tmp_path, code=code, start="2027-01-01", days=1)
    args = argparse.Namespace(action="new", approval=expired, root=tmp_path)
    with pytest.raises(FoundryError, match="crypto_dates"):
        desk.main(args, connect, folder)
    connect.assert_not_called()
    assert not folder.exists()

    args.approval = approval(tmp_path, code=code)
    folder.mkdir(mode=0o700)
    with desk._alone(folder), pytest.raises(FoundryError, match="crypto_running"):
        desk.main(args, connect, folder)
    connect.assert_not_called()

    assert desk.main(args, connect, folder) == {"created": True}
    connect.assert_called_once_with(None)
    with pytest.raises(FoundryError, match="crypto_active"):
        desk.main(args, connect, folder)
    connect.assert_called_once_with(None)


def test_run_reads_the_ledger_only_under_the_lock(
    world, tmp_path, monkeypatch  # noqa: F811
):
    """``new`` finishes just before ``run`` gets the lock. The new ledger must win."""
    folder = tmp_path / "made"
    desk.new(folder, approval(tmp_path), world.exchange, "c" * 64, START)
    locked, read = [], []
    alone = desk._alone

    def watched(path):
        locked.append(path)
        return alone(path)

    def opened(path):
        read.append(bool(locked))
        return Ledger(path)

    monkeypatch.setattr(desk, "_alone", watched)
    monkeypatch.setattr(desk, "Ledger", opened)
    with pytest.raises(FoundryError, match="crypto_code"):
        desk.run(folder, "d" * 64, lambda ledger: pytest.fail("built"))
    assert read == [True]


def test_run_without_a_campaign_is_refused(tmp_path):
    with pytest.raises(FoundryError, match="storage_unavailable"):
        desk.run(tmp_path / "none", "c" * 64, lambda ledger: pytest.fail("built"))
    with pytest.raises(FoundryError, match="crypto_ledger"):
        desk.run(tmp_path, "c" * 64, lambda ledger: pytest.fail("built"))
