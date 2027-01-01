"""Check that the independent paper watchdog can warn when its ledger vanishes."""

from datetime import timedelta
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace

import pytest

from signal_foundry import cli
from signal_foundry.trading import crypto_desk as original
from tests.test_crypto_runner import World


@pytest.mark.parametrize("case", ["missing", "damaged", "mode", "fresh", "stopped"])
def test_timer_does_not_need_a_healthy_ledger_to_report_failure(
    tmp_path, monkeypatch, capsys, case
):
    import os
    import pwd

    login = tmp_path / "login"
    login.mkdir(mode=0o700)
    monkeypatch.setattr(
        pwd,
        "getpwuid",
        lambda uid: SimpleNamespace(pw_uid=os.getuid(), pw_dir=str(login)),
    )
    monkeypatch.setenv("HOME", str(login))
    spec = spec_from_file_location("timer_under_test", original.__file__)
    assert spec is not None and spec.loader is not None
    desk = module_from_spec(spec)
    spec.loader.exec_module(desk)
    monkeypatch.setattr(cli, "crypto_desk", desk)
    folder = desk.HOME
    assert folder.resolve().is_relative_to(tmp_path)
    folder.mkdir(parents=True, mode=0o700)
    w = World(folder)
    w.ready = False
    w.step()
    assert not w.exchange.sent
    ledger = folder / "ledger.sqlite"
    assert ledger.stat().st_size > 0
    stale = case != "fresh"
    now = w.now + timedelta(minutes=21 if stale else 0)
    monkeypatch.setattr(desk, "_now", lambda: now)
    if case in ("missing", "damaged"):
        ledger.rename(folder / "preserved-invented-ledger")
        if case == "damaged":
            ledger.write_bytes(b"interrupted fixture")
            ledger.chmod(0o600)
    elif case == "mode":
        ledger.chmod(0o640)
    saved = ledger.read_bytes() if ledger.is_file() else None
    messages = []
    monkeypatch.setattr(desk.Banner, "send", lambda self, text: messages.append(text))

    result = cli.main(["--root", str(tmp_path), "crypto-paper", "watch"])
    output = capsys.readouterr()
    assert (ledger.read_bytes() if ledger.is_file() else None) == saved
    assert not w.exchange.sent
    if case in ("fresh", "stopped"):
        assert result == 0
    else:
        assert result != 0 and output.err
    assert len(messages) == int(stale), "A log alone does not notify the operator"
    assert all(
        str(tmp_path) not in m and w.ledger.campaign.account not in m for m in messages
    )
