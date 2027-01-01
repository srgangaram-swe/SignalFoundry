"""A successful exit request and a completed sale are different observations."""

import json
import os
import pwd
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace

import pytest

from signal_foundry import cli
from signal_foundry.trading import crypto_desk as source
from tests.test_crypto_runner import World


@pytest.mark.parametrize("followup", ["stop_now", "unavailable", "continue"])
def test_read_back_after_an_exit_request(followup, tmp_path, monkeypatch, capsys):
    login = tmp_path / "fictional-home"
    login.mkdir(mode=0o700)
    monkeypatch.setenv("HOME", str(login))
    monkeypatch.setattr(
        pwd,
        "getpwuid",
        lambda uid: SimpleNamespace(pw_uid=os.getuid(), pw_dir=str(login)),
    )
    spec = spec_from_file_location("desk_in_example", source.__file__)
    assert spec is not None and spec.loader is not None
    desk = module_from_spec(spec)
    spec.loader.exec_module(desk)
    monkeypatch.setattr(cli, "crypto_desk", desk)
    assert desk.HOME.resolve().is_relative_to(tmp_path)
    desk.HOME.mkdir(parents=True, mode=0o700)
    case = World(desk.HOME)
    monkeypatch.setattr(desk, "_now", lambda: case.now)
    case.step(30)

    def read(*action):
        status = cli.main(["--root", str(tmp_path), "crypto-paper", *action])
        output = capsys.readouterr()
        assert status == 0 and not output.err
        return json.loads(output.out)

    initial = read("status")
    assert len(initial["held"]) == 2
    assert initial["holds"] == [] and not initial["order_waiting"]
    mark = len(case.exchange.sent)
    assert read("exit", "--by", "owner")["holds"] == ["exit"]
    after = read("status")
    assert after["holds"] == ["exit"] and not after["order_waiting"]
    assert after["held"] == initial["held"] and len(case.exchange.sent) == mark

    if followup == "unavailable":
        case.exchange.down = True
    if followup != "stop_now":
        case.step(30)
    report = read("status")
    assert "exit" in report["holds"]
    sent = case.exchange.sent[mark:]
    if followup == "continue":
        assert len(sent) == 2 and all(o.side == "sell" for o in sent)
        assert all(case.sold(p) for p in initial["held"])
        assert not report["order_waiting"] and not report["orders_never_found"]
    else:
        assert not sent
        assert report["held"] == initial["held"]
        assert all(not case.sold(p) for p in initial["held"])
