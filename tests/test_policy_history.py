"""End-to-end check of the offline history, including untrusted files."""

from __future__ import annotations

import hashlib
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from foundry_build import opening_reference, policy_history
from foundry_build.policy_fixture import make_fixture
from signal_foundry.boundary import FoundryError, decode, encode
from signal_foundry.cli import main
from signal_foundry.trading.policy_lab.contracts import PolicyReport
from signal_foundry.trading.policy_lab.history import (
    PolicyHistory,
    StudyWindow,
    load_history,
)
from signal_foundry.trading.policy_lab.plan import read_plan
from signal_foundry.trading.policy_lab.service import PolicyLab
from tests.paper_helpers import ROOT
from tests.test_policy_integration import _server
from tests.test_research_api import HEADERS
from tests.test_research_integration import runner as runner

HISTORY = "/api/v1/policy-history"


@pytest.mark.usefixtures("runner")
def test_history_from_fresh_worker_to_local_http(tmp_path, capsys):
    panel = make_fixture(tmp_path / "demo", opening=True)
    state = tmp_path / "work"
    response = PolicyLab(ROOT, state, panel).compare()
    assert response.opening and len(response.opening) == len(response.days)
    local = tmp_path / "first.json"
    local.write_bytes(encode(response.wire()))
    policy_history.main([str(tmp_path / "desk"), "--window", "example", str(local)])
    target = next((tmp_path / "desk").glob("*.jsonl"))
    assert target.name in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        policy_history.pack(target.parent, [("example", [local])])
    earlier = PolicyLab(ROOT, state, panel, target)
    with TestClient(
        _server(tmp_path, policy_lab=earlier), base_url="http://127.0.0.1:8765"
    ) as http:
        obj = http.get(HISTORY)
        assert obj.status_code == 200
        assert obj.json()["windows"][0]["blocks"] == [response.wire()]
        assert http.post(HISTORY, json={}).status_code == 403
        assert http.post(HISTORY, json={}, headers=HEADERS).status_code == 405
        assert str(tmp_path) not in obj.text
    report = tmp_path / "summary.json"
    opening_reference.main([str(report), str(local)])
    result = decode(report.read_bytes())
    assert result["methods"][0]["trips"] == 2 and result["days"] == 2
    assert all(c["contrast"]["blocks"] == 1 for c in result["comparisons"])
    assert not any(m["at_goal"] for m in result["methods"])
    with pytest.raises(ValueError, match="opening"):
        opening_reference.summary([])
    with pytest.raises(ValueError):
        opening_reference.aggregate([], 1)
    lost = (
        response.opening[0]
        .orders[0]
        .model_copy(update=dict(outcome="gap", net=None, trade=None))
    )
    assert not opening_reference.aggregate([lost], 1)["complete"]
    with pytest.raises(SystemExit):
        opening_reference.main([str(report), *([str(local)] * 25)])
    other = read_plan(make_fixture(tmp_path / "other", news=False))
    with pytest.raises(FoundryError, match="history_identity"):
        load_history(ROOT, target, other)
    with pytest.raises(ValueError):
        policy_history.pack(tmp_path / "out", [("example", [])])
    with pytest.raises(ValueError):
        policy_history.pack(tmp_path / "out", [])
    with pytest.raises(ValidationError):
        StudyWindow(purpose="opening", blocks=(response,))
    example = StudyWindow(purpose="example", blocks=(response,))
    with pytest.raises(ValidationError):
        PolicyHistory(windows=(example, example))
    with pytest.raises(ValidationError):
        StudyWindow(
            purpose="example",
            blocks=(response, response.model_copy(update={"opening": None})),
        )
    changed = response.wire()
    for wrong in [[], [changed["opening"][0]], changed["opening"] * 3]:
        with pytest.raises(ValidationError):
            PolicyReport.model_validate({**changed, "opening": wrong})
    for k in ("entry", "buy", "low", "stopped"):
        false = deepcopy(changed)
        false["opening"][0]["orders"][0]["trade"][k] = True
        with pytest.raises(ValidationError):
            PolicyReport.model_validate(false)
    # Changing a file after startup cannot change the served record.
    target.write_bytes(b"{}")
    assert earlier.history.windows[0].blocks[0] == response
    with pytest.raises(FoundryError, match="history_digest"):
        load_history(ROOT, target, earlier.plan)


def test_history_unavailable_garbage_and_privacy(tmp_path, capsys):
    with TestClient(_server(tmp_path), base_url="http://127.0.0.1:8765") as http:
        assert http.get(HISTORY).json()["code"] == "history_missing"
    panel = read_plan(make_fixture(tmp_path / "example"))
    assert main(["serve", "--policy-history", "file"]) == 1
    assert "policy_mode" in capsys.readouterr().err
    directory = tmp_path / "bad"
    directory.mkdir(mode=0o700)
    for body in [b"{}", b"{}\n" * 10, b'{"x":1,"x":2}']:
        file = directory / (hashlib.sha256(body).hexdigest() + ".jsonl")
        file.write_bytes(body)
        with pytest.raises(FoundryError, match="history_input|invalid_json"):
            load_history(ROOT, file, panel)
    directory.chmod(0o755)
    with pytest.raises(FoundryError, match="history_mode"):
        load_history(ROOT, file, panel)
