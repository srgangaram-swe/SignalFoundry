"""Exercise actual isolated fit, validation, immutable publication and HTTP."""

from __future__ import annotations

import hashlib
import json
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from foundry_build import pace_crosscheck, pace_reference, policy_history
from foundry_build.policy_fixture import make_fixture
from signal_foundry.boundary import MAX_EVIDENCE_BYTES, FoundryError, decode, encode
from signal_foundry.cli import main
from signal_foundry.trading.pace import engine
from signal_foundry.trading.pace.service import PaceLab
from signal_foundry.trading.policy_lab.plan import Work
from signal_foundry.trading.policy_lab.service import PolicyLab
from tests.paper_helpers import ROOT
from tests.test_policy_integration import _server
from tests.test_research_api import HEADERS
from tests.test_research_integration import runner as runner

ENDPOINT = "/api/v1/pace"
HOST = "http://127.0.0.1:8765"


def test_signalattice_matches_every_trailing_width():
    assert pace_crosscheck.compare(ROOT) < 1e-10


@pytest.mark.usefixtures("runner")
def test_cli_real_worker_persistence_and_replay(tmp_path, capsys, monkeypatch):
    path = make_fixture(tmp_path / "input", pace=True, test_days=1)
    state = tmp_path / "state1"
    prefix = ["--root", str(ROOT), "--state", str(state)]
    assert main([*prefix, "--policy-plan", str(path), "pace"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["order_authorized"] is False and len(output["books"]) == 30
    assert output["source"] == "fixture" and len(output["sessions"][0]["scores"]) == 14
    assert output["version"] == "pace-2"
    assert output["scheduled_envelope"] == output["sessions"][0]["scheduled"]
    assert str(path) not in str(output)
    dst = tmp_path / "desk"
    report = tmp_path / "demo.json"
    report.write_bytes(encode(output))
    pace_reference.main([str(dst), str(report)])
    target = next(dst.glob("*.jsonl"))
    assert target.name in capsys.readouterr().out
    rows = decode(target.with_suffix(".json").read_bytes(), MAX_EVIDENCE_BYTES)
    assert len(rows["books"]) == 30 and len(rows["scores"]) == 14
    assert rows["books"][0]["idle"] == 1 and rows["observed"]["full_days"] == 1
    scheduled = rows["observed"]["scheduled"]
    assert scheduled["maximum"] == output["scheduled_envelope"][-1]
    assert scheduled["maximum"] <= scheduled["frictionless"]
    with pytest.raises(FileExistsError):
        pace_reference.main([str(dst), str(report)])
    with pytest.raises(SystemExit):
        pace_reference.main([str(dst)] + [str(report)] * 13)
    lab = PaceLab(ROOT, state, path, target)
    with patch("uvicorn.run") as launch:
        assert (
            main(
                [
                    *prefix,
                    "serve",
                    "--pace-plan",
                    str(path),
                    "--pace-history",
                    str(target),
                ]
            )
            == 0
        )
        assert launch.call_args.kwargs["host"] == "127.0.0.1"
    ordinary = PolicyLab(ROOT, state, path)
    with TestClient(
        _server(tmp_path, pace=lab, policy_lab=ordinary), base_url=HOST
    ) as http:
        get = http.get(ENDPOINT)
        assert get.status_code == 200 and get.json() == {"blocks": [output]}
        assert http.post(ENDPOINT, json={}).status_code == 403

        def post(**changes):
            return http.post(ENDPOINT, json=changes, headers=HEADERS)

        for key in (
            "account",
            "location",
            "orders",
            "symbols",
            "backend",
            "minute",
            "seed",
        ):
            assert post(**{key: "arbitrary"}).status_code == 422
        assert post().json() == get.json()
        assert http.get("/api/v1/paper").json()["enabled"] is False

        def collide():
            assert post().status_code == 429
            assert (
                http.post("/api/v1/policies", json={}, headers=HEADERS).status_code
                == 429
            )
            return lab.history

        monkeypatch.setattr(lab, "compare", collide)
        assert post().json() == get.json()
    other = PaceLab(ROOT, state, path)
    for change, error in [
        ({"build": "0" * 64}, "pace_identity"),
        ({"plan_digest": "1" * 64}, "pace_identity"),
        ({"source": "historical"}, "pace_identity"),
        ({"books": []}, "pace_worker"),
    ]:
        monkeypatch.setattr(other.runner, "call", Mock(return_value=output | change))
        with pytest.raises(FoundryError, match=error):
            other.compare()
    target.write_bytes(b"{}")
    with pytest.raises(FoundryError, match="history_digest"):
        PaceLab(ROOT, state, path, target)
    for body in (b"{}", b"{}\n" * 13):
        invalid = dst / (hashlib.sha256(body).hexdigest() + ".jsonl")
        invalid.write_bytes(body)
        with pytest.raises(FoundryError, match="pace_archive"):
            PaceLab(ROOT, state, path, invalid)


def test_no_implicit_read_or_broker_authority(tmp_path, capsys):
    for args, error in [
        (["pace"], "pace_missing"),
        (["serve", "--pace-history", "example"], "pace_plan"),
        (
            ["serve", "--monitor-account", "alpaca-paper", "--pace-plan", "plan"],
            "policy_mode",
        ),
    ]:
        assert main(args) == 1
        assert error in capsys.readouterr().err
    panel = make_fixture(tmp_path / "good", pace=True)
    lab = PaceLab(ROOT, tmp_path / "local", panel)
    for kw in ({"monitor": Mock()}, {"paper_factory": Mock()}):
        with pytest.raises(FoundryError, match="policy_mode"):
            _server(tmp_path, pace=lab, **kw)
    with TestClient(_server(tmp_path), base_url=HOST) as http:
        assert http.get(ENDPOINT).status_code == 409
        assert http.post(ENDPOINT, json={}, headers=HEADERS).status_code == 409
    for name, opts in [("short", dict(news=False)), ("news", dict(technical=True))]:
        with pytest.raises(FoundryError, match="pace_plan"):
            PaceLab(ROOT, tmp_path / "local", make_fixture(tmp_path / name, **opts))
    job = Work(location=str(panel), plan_digest="e" * 64)
    with pytest.raises(FoundryError, match="pace_changed"):
        engine.compare(ROOT, job)
    with pytest.raises(ValueError):
        policy_history.publish(tmp_path / "empty", [])
    open_dir = tmp_path / "unsafe"
    open_dir.mkdir()
    open_dir.chmod(0o755)
    with pytest.raises(FoundryError, match="unsafe_directory"):
        policy_history.publish(open_dir, [b"{}"])
    with pytest.raises(ValueError):
        make_fixture(tmp_path / "invalid", pace=True, opening=True)
