"""Real numerical worker, CLI, API, identity checks and hostile results."""

import json
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from foundry_build.policy_fixture import make_fixture
from signal_foundry.api import create_app
from signal_foundry.boundary import FoundryError
from signal_foundry.cli import main
from signal_foundry.manager import Manager
from signal_foundry.store import Store
from signal_foundry.trading.policy_lab import engine
from signal_foundry.trading.policy_lab.contracts import PolicyReport
from signal_foundry.trading.policy_lab.plan import Work
from signal_foundry.trading.policy_lab.service import PolicyLab
from tests.paper_helpers import ROOT
from tests.research_helpers import FakeRunner
from tests.test_research_api import HEADERS
from tests.test_research_integration import runner as runner

ENDPOINT = "/api/v1/policies"


def _server(tmp_path, **kw):
    return create_app(lambda: Manager(Store(tmp_path / "state"), FakeRunner()), **kw)


def _reject_tampering(rows):
    for field, value in (
        ("events", 0),
        ("backend", "xgboost"),
        ("order_authorized", True),
        ("order_authorized", 0),
        ("seed", 18),
        ("environment", "broker"),
        ("scored", 10000),
        ("missing_minutes", True),
        ("hindsight", [None]),
        ("hindsight", []),
        ("symbols", ["AAA"] * 5),
        ("refits", rows["refits"][1:]),
        ("trials", rows["trials"][:-1]),
    ):
        with pytest.raises(ValidationError):
            PolicyReport.model_validate({**rows, field: value})
    for group, field, value in (
        ("scores", "rows", 0),
        ("scores", "ranked_slots", 45),
        ("refits", "through", rows["refits"][0]["at"]),
        ("refits", "ppo_kl", 0.021),
        ("refits", "ppo_updates", 49),
        ("refits", "q_observed", 91),
        ("refits", "examples", 901),
        ("scores", "mae", "0"),
        ("scores", "rank_correlation", None),
    ):
        changed = deepcopy(rows)
        changed[group][0][field] = value
        with pytest.raises(ValidationError):
            PolicyReport.model_validate(changed)
    changed = deepcopy(rows)
    trial = changed["trials"][-1]
    first = trial["orders"][0]
    first["symbol"] = "DEMOE"
    with pytest.raises(ValidationError, match="Unmatched execution parents"):
        PolicyReport.model_validate(changed)


@pytest.mark.usefixtures("runner")
def test_http_cli_exact_replay_paired_stocks_and_fees(tmp_path, capsys, monkeypatch):
    path = make_fixture(tmp_path / "input", test_days=1)
    state = tmp_path / "cli"
    assert (
        main(
            [
                "--root",
                str(ROOT),
                "--state",
                str(state),
                "--policy-plan",
                str(path),
                "policies",
            ]
        )
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    lab = PolicyLab(ROOT, state, path)
    app = _server(tmp_path, policy_lab=lab)
    with TestClient(app, base_url="http://127.0.0.1:8765") as http:
        assert http.get(ENDPOINT).status_code == 405

        def post(**params):
            return http.post(ENDPOINT, json=params, headers=HEADERS)

        for f in ("location", "symbol", "account", "source", "order", "key", "backend"):
            assert post(**{f: "x"}).status_code == 422
        assert post().json() == output
        assert output["order_authorized"] is False
        assert "headline" not in str(output) and str(tmp_path) not in str(output)
        status = http.get("/api/v1/paper").json()
        assert status["configured"] is False and status["enabled"] is False
        assert (
            http.post(
                "/api/v1/paper", json={"operation": "probe"}, headers=HEADERS
            ).status_code
            == 409
        )
        old = lab.compare

        def overlap():
            assert post().status_code == 429
            return PolicyReport.model_validate(output)

        # A cleanup error must not reuse the previous evidence or retain the slot.
        with patch.object(
            lab,
            "compare",
            side_effect=FoundryError(
                "worker_cleanup", "Worker shutdown could not be confirmed.", 503
            ),
        ):
            failed = post()
            assert failed.status_code == 503
            assert failed.json() == {
                "schema_version": "1.0.0",
                "code": "worker_cleanup",
                "detail": "Worker shutdown could not be confirmed.",
            }
        monkeypatch.setattr(lab, "compare", overlap)
        assert post().status_code == 200
        monkeypatch.setattr(lab, "compare", old)
    r = PolicyReport.model_validate(output)
    assert len(r.days) == 1 and len(r.trials) == 15 and len(r.scores) == 6
    assert r.zero_mae > 0 and r.backend == "histogram" and r.source == "fixture"
    assert [b.examples for b in r.refits] == [360, 375, 390]
    assert r.refits[2].at - r.refits[0].at == timedelta(hours=4)
    assert all(b.through < b.at and b.episodes == b.examples for b in r.refits)
    assert all(row.rows == 45 for row in r.scores)
    by = {a.method: a for a in r.trials}
    assert len(by["immediate"].orders) == 9 and by["bag"].orders
    for order in by["immediate"].orders:
        assert order.net == pytest.approx(order.sell * 0.999 - order.buy * 1.001)
    for base, other in [
        ("immediate", "midpoint"),
        ("immediate", "q_timing"),
        ("immediate", "ppo_timing"),
        ("bag", "bag_ppo"),
        ("bag", "bag_q"),
    ]:
        a, b = by[base], by[other]
        saving = 0.0
        for left, right in zip(a.orders, b.orders, strict=True):
            assert (left.symbol, left.slot, left.sell) == (
                right.symbol,
                right.slot,
                right.sell,
            )
            saving += (left.buy - right.buy) * 1.001
        assert saving == pytest.approx(b.totals.net - a.totals.net)
    _reject_tampering(output)
    extra = deepcopy(output)
    extra["refits"][0]["examples"] = 361
    monkeypatch.setattr(lab.runner, "call", Mock(return_value=extra))
    with pytest.raises(FoundryError, match="policy_identity"):
        lab.compare()
    monkeypatch.setattr(lab.runner, "call", lambda *a: {})
    with pytest.raises(FoundryError, match="policy_contract"):
        lab.compare()
    for key, value in [
        ("build", "0" * 64),
        ("plan_digest", "5" * 64),
        ("source", "historical"),
        ("worker", {**output["worker"], "package": "a" * 64}),
        ("missing_minutes", 90000),
    ]:
        monkeypatch.setattr(
            lab.runner, "call", Mock(return_value={**output, key: value})
        )
        with pytest.raises(FoundryError, match="policy_identity"):
            lab.compare()


def test_no_plan_and_account_modes_are_exclusive(tmp_path, capsys):
    path = make_fixture(tmp_path / "demo")
    assert main(["policies"]) == 1 and "policy_missing" in capsys.readouterr().err
    assert (
        main(["--policy-plan", str(path), "serve", "--monitor-account", "alpaca-paper"])
        == 1
    )
    assert "policy_mode" in capsys.readouterr().err
    with patch("signal_foundry.cli.Monitor") as broker:
        assert main(["--policy-plan", str(path), "inspect-live"]) == 1
        assert "policy_mode" in capsys.readouterr().err
        broker.assert_not_called()
    with pytest.raises(SystemExit):
        main(["--policy-plan", str(path), "--paper-config", str(path), "policies"])
    lab = PolicyLab(ROOT, tmp_path / "work", path)
    for kw in ({"monitor": Mock()}, {"paper_factory": Mock()}):
        with pytest.raises(FoundryError, match="policy_mode"):
            _server(tmp_path, policy_lab=lab, **kw)
    with TestClient(_server(tmp_path), base_url="http://127.0.0.1:8765") as http:
        assert http.post(ENDPOINT, json={}, headers=HEADERS).status_code == 409


def test_changed_input_and_no_recovery_from_bad_features(tmp_path, monkeypatch):
    path = make_fixture(tmp_path / "demo", news=False)
    lab = PolicyLab(ROOT, tmp_path / "work", path)
    job = Work(location=str(path), plan_digest=lab.plan.identity)
    with pytest.raises(FoundryError, match="policy_changed"):
        engine.compare(ROOT, job.model_copy(update={"plan_digest": "a" * 64}))
    b, events = engine.inputs(path.parent, lab.plan)
    assert not events
    with patch.object(engine, "version", side_effect=engine.PackageNotFoundError):
        with pytest.raises(FoundryError, match="policy_backend"):
            engine.compare(ROOT, job)
    requested = lab.plan.model_copy(update={"backend": "xgboost"})
    with patch.object(
        engine, "version", side_effect=lambda k: "3.3.0" if k == "xgboost" else "1.9.0"
    ):
        runtime = engine._toolchain(ROOT, requested)
        assert runtime.xgboost == "3.3.0" and runtime.sklearn == "1.9.0"
    monkeypatch.setattr(engine, "version", lambda k: "1.9.0")
    original = b.copy()
    b[-1, :, 0:20, :] = np.nan
    monkeypatch.setattr(engine, "inputs", lambda *_: (b, events))
    with pytest.raises(FoundryError, match="policy_study"):
        engine.compare(ROOT, job)

    def crash(*args):
        raise FoundryError("policy_backend", "Missing backend")

    monkeypatch.setattr(engine, "inputs", lambda *_: (original, events))
    monkeypatch.setattr(engine, "fit", crash)
    with pytest.raises(FoundryError, match="policy_backend"):
        engine.compare(ROOT, job)
