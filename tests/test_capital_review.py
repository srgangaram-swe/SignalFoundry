"""Recompute the real locked checklist without manufacturing attestations."""

import json
from contextlib import closing
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from signal_foundry.api import create_app
from signal_foundry.boundary import FoundryError, encode
from signal_foundry.capital import review
from signal_foundry.capital.ticket import CHECKLIST
from signal_foundry.cli import main
from signal_foundry.manager import Manager
from signal_foundry.store import Store
from signal_foundry.trading.models import Account
from signal_foundry.trading.service import PaperService, StudyService
from signal_foundry.trading.store import Journal
from tests.minute_helpers import inputs
from tests.paper_helpers import NOW, ROOT, config
from tests.research_helpers import FakeRunner
from tests.test_paper_integration import configured as configured
from tests.test_paper_integration import dossier as dossier
from tests.test_research_integration import runner as runner


def test_no_inputs_and_no_authority_even_with_a_successful_rehearsal(
    tmp_path, capsys, runner
):
    status = main(
        ["--root", str(ROOT), "--state", str(tmp_path / "review"), "capital-review"]
    )
    assert status == 0
    result = json.loads(capsys.readouterr().out)
    assert result["outcome"] == "NO_GO" and result["context"] == "unconfigured"
    assert not result["live_authorized"] and result["approved_usd"] == 0
    assert result["checklist"] == CHECKLIST and len(result["items"]) == 17
    assert not any(i["met"] for i in result["items"])
    path, _ = inputs(tmp_path)
    desk = StudyService(ROOT, tmp_path / "replay", path)
    app = create_app(
        lambda: Manager(Store(tmp_path / "daily"), FakeRunner()),
        paper_factory=lambda: desk,
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as http:
        output = http.get("/api/v1/capital-review")
        assert output.status_code == 200
        assert output.json()["context"] == "offline"
        assert output.json()["items"] == result["items"]
        assert "account_digest" not in output.text and str(tmp_path) not in output.text


def test_candidate_pointer_is_read_only_and_evidence_expires(
    tmp_path, dossier, configured, runner, monkeypatch
):
    engine, journal, _, path = dossier
    engine.qualification()
    at = NOW
    monkeypatch.setattr(review, "now", lambda: at)
    a = Account(
        digest=config().account_digest,
        observed_at=NOW,
        cash="200",
        equity="200",
        positions=(),
        buying_power="200",
        blocked=False,
    )
    for k, v in [
        ("state", "ready"),
        ("account", a.wire()),
        ("last_action", "reconcile"),
    ]:
        journal.set(k, v, kind="test")
    count = journal.event_count()
    value = review.review(ROOT, tmp_path / "check", configured)
    assert value.qualification == "verified"
    assert {i.key for i in value.items if i.met} == {
        "qualified_candidate",
        "broker_state_known",
    }
    assert value.outcome == "NO_GO" and journal.event_count() == count
    assert config().account_digest not in value.model_dump_json()
    at = NOW + timedelta(minutes=5)
    path.write_bytes(b"{}")
    result = review.review(ROOT, tmp_path / "check", configured)
    assert result.qualification == "invalid" and not any(i.met for i in result.items)
    assert journal.event_count() == count
    journal.set("code", "e" * 64, kind="tamper")
    with pytest.raises(FoundryError, match="capital_binding"):
        review.review(ROOT, tmp_path / "check", configured)


def test_dates_counts_and_clock_binding(tmp_path, configured):
    with closing(Journal(configured.state)) as j:
        day = NOW.date().isoformat()
        created = NOW - timedelta(days=1)
        first = created.date().isoformat()
        observation = {
            "date": day,
            "at": NOW.isoformat(),
            "flat": True,
            "source": "alpaca-paper",
            "equity": "100",
        }
        report = {
            "created_at": created.isoformat(),
            "reported_at": NOW.isoformat(),
            "schema_version": "paper-campaign-1",
            "decision": "NO_GO",
            "config_identity": configured.config.identity,
            "plan_identity": configured.config.plan.identity,
            "elapsed_days": 1,
            "scheduled_dates": [first, day],
            "observations": [None, observation],
            "missing_dates": [first],
        }
        j.set("created", created.isoformat(), kind="test")
        assert review._period(j, configured, NOW).reported is None

        def store(data):
            j.set("session/" + day, data["observations"][-1], kind="test")
            j.set("campaign", j.artifact(data), kind="test")

        store(report)
        period = review._period(j, configured, NOW)
        assert (period.scheduled, period.elapsed_days, period.flat, period.missing) == (
            2,
            1,
            1,
            1,
        )
        for update in [
            {"missing_dates": []},
            {"elapsed_days": True},
            {"decision": "GO"},
            {"scheduled_dates": [day, day]},
            {"observations": [None, {**observation, "at": created.isoformat()}]},
            {"observations": [None, {**observation, "source": "fixture"}]},
        ]:
            store({**report, **update})
            with pytest.raises(FoundryError, match="capital_period"):
                review._period(j, configured, NOW)


def test_checklist_cannot_override_authority(tmp_path, runner):
    payload = runner.call("alphaforge", "capital-review", {"request": {"verified": []}})
    payload["verdict"]["ready"] = True
    with pytest.raises(FoundryError, match="capital_checklist"):
        review._items(payload, {})
    with pytest.raises(FoundryError):
        runner.call(
            "alphaforge",
            "capital-review",
            {"request": {"verified": ["owner_approval"]}},
        )
    path = tmp_path / "no-account.json"
    path.write_bytes(encode(config(enabled=False, account_digest="0" * 64).wire()))
    unbound = PaperService(ROOT, tmp_path / "unbound", path)
    assert review.review(ROOT, tmp_path / "check", unbound).context == "unbound"
