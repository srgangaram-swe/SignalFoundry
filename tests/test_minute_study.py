"""Exercise the CLI, HTTP, private journal and worker without a network account."""

import hashlib
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import signal_foundry.cli as cli
import signal_foundry.trading.study as study
from signal_foundry.api import create_app
from signal_foundry.boundary import FoundryError, decode, encode
from signal_foundry.manager import Manager
from signal_foundry.store import Store
from signal_foundry.trading.local_data import (
    HEADER,
    LocalPlan,
    load_plan,
    local_bars,
)
from signal_foundry.trading.market_time import MINUTE, calendar, complete_days
from signal_foundry.trading.service import Action, StudyService
from signal_foundry.trading.store import Journal
from tests.minute_helpers import SESSIONS, inputs
from tests.paper_helpers import NOW, ROOT
from tests.research_helpers import FakeRunner
from tests.test_research_api import HEADERS


def test_cli_then_browser_share_a_private_replay(tmp_path, capsys):
    path, plan = inputs(tmp_path)
    state = tmp_path / "first-run"
    args = ["--root", str(ROOT), "--state", str(state), "--minute-study", str(path)]
    assert cli.main([*args, "study"]) == 0
    output = capsys.readouterr().out
    first = decode(output.encode(), 65536)
    assert first["status"]["environment"] == "offline-study"
    assert first["status"]["last_action"] == "train"
    assert first["status"]["configured"] is False
    assert first["status"]["workbench"]["study"]["decision"] == "NO_GO"
    assert first["status"]["workbench"]["study"]["results"][0]["trades"] == 5
    for field in (
        "intercept",
        "slope",
        "volume",
        "bars.csv",
        str(tmp_path),
        "broker_id",
    ):
        assert field not in output
    service = StudyService(ROOT, state, path)
    assert load_plan(path).identity == plan.identity
    for folder in (state, *[p for p in state.rglob("*") if p.is_dir()]):
        assert folder.stat().st_mode & 0o077 == 0
    manager = Manager(Store(tmp_path / "daily"), FakeRunner())
    with TestClient(
        create_app(lambda: manager, paper_factory=lambda: service),
        base_url="http://127.0.0.1:8765",
    ) as http:
        url = "/api/v1/paper"
        assert http.get(url).json() == first["status"]
        replay = http.post(url, headers=HEADERS, json={"operation": "train"})
        assert replay.status_code == 200 and replay.json() == first
        for command in (
            "initialize",
            "preview",
            "acquire",
            "probe",
            "start",
            "cycle",
            "cancel",
        ):
            denied = http.post(url, headers=HEADERS, json={"operation": command})
            assert denied.status_code == 409 and "study_only" in denied.text
        assert http.post(url + "/stop", headers=HEADERS, json={}).status_code == 409
        assert http.get(url).json() == first["status"]
        (tmp_path / "AAA.csv").write_bytes(b"changed")
        stale = http.post(url, headers=HEADERS, json={"operation": "train"})
        assert stale.status_code == 422 and "study_digest" in stale.text
        assert (
            http.get(url).json()["workbench"]["study"]["artifact"] == first["artifact"]
        )
    assert cli.main(["study"]) == 1
    assert "study_configuration" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([*args, "--paper-config", str(path), "study"])


def test_changed_config_after_launch_cannot_train_in_old_state(tmp_path):
    path, plan = inputs(tmp_path)
    service = StudyService(ROOT, tmp_path / "state", path)
    assert service.status().workbench.study is None
    path.write_bytes(encode({**plan.wire(), "window": 5}))
    with pytest.raises(FoundryError, match="study_only"):
        service.action(Action(operation="train"))
    assert service.status().workbench.study is None
    assert service.state != StudyService(ROOT, tmp_path / "state", path).state


def test_training_rechecks_inputs_and_stored_digest(tmp_path, monkeypatch):
    _, plan = inputs(tmp_path)
    journal = Journal(tmp_path / "private")
    try:
        with pytest.raises(FoundryError, match="study_missing"):
            study.require_study(ROOT, journal, plan)
        with pytest.raises(FoundryError, match="future_data"):
            study.train(ROOT, journal, plan, tmp_path, plan.end - MINUTE)
        with monkeypatch.context() as patch:
            ids = iter(["a" * 64, "b" * 64])
            patch.setattr(study, "code_identity", lambda root: next(ids))
            with pytest.raises(FoundryError, match="study_identity"):
                study.train(ROOT, journal, plan, tmp_path, NOW)
        assert journal.get("study") is None
        original = study.train(ROOT, journal, plan, tmp_path, NOW)
        report = study.require_study(ROOT, journal, plan)
        with pytest.raises(FoundryError, match="study_identity"):
            study.require_study(ROOT, journal, plan.model_copy(update={"window": 6}))
        broken = report.wire()
        broken["instruments"][0]["score"]["model_identity"] = "d" * 64
        journal.set("study", journal.artifact(broken), kind="injected_mismatch")
        with pytest.raises(FoundryError, match="study_identity"):
            study.require_study(ROOT, journal, plan)
        with pytest.raises(FoundryError, match="study_identity"):
            study.train(ROOT, journal, plan, tmp_path, NOW)
        journal.set("study", original, kind="inject_corruption")
        (journal.root / "artifacts" / f"{original}.json").write_bytes(b"{}")
        with pytest.raises(FoundryError, match="paper_integrity"):
            study.train(ROOT, journal, plan, tmp_path, NOW)
    finally:
        journal.close()


def test_calendar_validation_and_eastern_dst(tmp_path):
    _, plan = inputs(tmp_path)
    first = {"date": "2026-03-06", "open": "09:30", "close": "16:00"}
    last = {
        "date": "2026-03-09",
        "open": "09:30",
        "close": "13:00",
        "settlement_date": "unused",
    }
    before, after = calendar([first, last])
    assert before.opening.hour == 14 and after.opening.hour == 13
    assert after.closing - after.opening == timedelta(minutes=210)
    for rows in (
        None,
        [],
        [None],
        [{}],
        [last, first],
        [first, first],
        [{**first, "date": "2026-03-07"}],
        [{**first, "open": "08:30"}],
        [{**first, "close": "16:01"}],
        [{**first, "date": "2026-02-30"}],
    ):
        with pytest.raises(FoundryError, match="calendar_contract"):
            calendar(rows)
    for boundary in (
        SESSIONS[2].opening,
        SESSIONS[-1].closing,
        SESSIONS[4].opening + MINUTE,
    ):
        with pytest.raises(FoundryError, match="study_split"):
            complete_days(plan.model_copy(update={"selection_end": boundary}), SESSIONS)
    for updates in (
        {"digests": plan.digests[:2]},
        {"digests": (*plan.digests, "1" * 64)},
        {"digests": [plan.digests[0]] * 3},
        {"sessions": plan.sessions[::-1]},
        {"start": plan.start + MINUTE},
        {"broker": "real"},
        {"enabled": True},
        {"symbols": ["../A", "BBB", "CCC"]},
    ):
        with pytest.raises(ValidationError):
            LocalPlan.model_validate({**plan.wire(), **updates})


@pytest.mark.parametrize(
    "row",
    [
        b"bad header,\n",
        b"",
        b"\n" * 100_001,
        (HEADER + "\n" + "a" * 257).encode(),
        (HEADER + "\n2026-08-03 09:30:01,1,2,1,2,10").encode(),
        (HEADER + "\n2026-08-03 09:30:00,1,2,1,3,10").encode(),
        (HEADER + "\n2026-08-03 09:30:00,1,2,1,1,NaN").encode(),
        (HEADER + 2 * "\n2026-08-03 09:30:00,1,2,1,1,10").encode(),
        (HEADER + "\n").encode() + b"\xff",
    ],
)
def test_csv_format_is_fail_closed(tmp_path, row):
    _, plan = inputs(tmp_path)
    (tmp_path / "AAA.csv").write_bytes(row)
    pinned = plan.model_copy(
        update={"digests": (hashlib.sha256(row).hexdigest(), *plan.digests[1:])}
    )
    with pytest.raises(FoundryError, match="study_rows|study_csv"):
        local_bars(tmp_path, pinned, "AAA")


def test_omit_extended_hours_and_reject_unsafe_paths(tmp_path):
    _, plan = inputs(tmp_path)
    with pytest.raises(FoundryError, match="study_symbol"):
        local_bars(tmp_path, plan, "DDD")
    path = tmp_path / "AAA.csv"
    raw = path.read_bytes() + b"2026-08-10 16:00:00,1,1,1,1,10\n"
    path.write_bytes(raw)
    pinned = plan.model_copy(
        update={"digests": (hashlib.sha256(raw).hexdigest(), *plan.digests[1:])}
    )
    _, rows = local_bars(tmp_path, pinned, "AAA")
    assert len(rows) == 270 and rows[-1].at < plan.end
    path.rename(tmp_path / "moved")
    path.symlink_to(tmp_path / "moved")
    with pytest.raises(FoundryError, match="resource_unavailable"):
        local_bars(tmp_path, pinned, "AAA")
    state = tmp_path / "shared"
    state.mkdir()
    state.chmod(0o755)
    with pytest.raises(FoundryError, match="unsafe_directory"):
        StudyService(ROOT, state, tmp_path / "study.json")
