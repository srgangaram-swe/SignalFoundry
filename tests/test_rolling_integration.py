"""Use the real locked worker at both boundaries, with no broker or data keys."""

import json
from contextlib import closing
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from foundry_build.rolling_reference import cohort, study_identity
from signal_foundry.api import create_app
from signal_foundry.boundary import FoundryError
from signal_foundry.cli import main
from signal_foundry.manager import Manager
from signal_foundry.runner import Runner
from signal_foundry.store import Store
from signal_foundry.trading.backtest import BacktestRequest
from signal_foundry.trading.rolling.audit import reconcile
from signal_foundry.trading.rolling.contracts import RollingReport
from signal_foundry.trading.rolling.service import rolling
from signal_foundry.trading.service import StudyService
from signal_foundry.trading.store import Journal
from signal_foundry.trading.study import train
from tests.paper_helpers import ROOT
from tests.research_helpers import FakeRunner
from tests.rolling_helpers import panel
from tests.test_research_api import HEADERS
from tests.test_research_integration import runner as runner


def study(folder, **conditions):
    folder.mkdir(mode=0o700, exist_ok=True)
    path, plan = panel(folder, **conditions)
    desk = StudyService(ROOT, folder / "state", path)
    with closing(Journal(desk.state)) as journal:
        artifact = train(ROOT, journal, plan, folder, datetime.now(UTC))
    return desk, BacktestRequest(symbol="AAA", artifact=artifact)


@pytest.mark.usefixtures("runner")
def test_worker_determinism_and_future_perturbation(tmp_path, capsys):
    folder = tmp_path / "normal"
    desk, selection = study(folder)
    base = [
        "--root",
        str(ROOT),
        "--state",
        str(folder / "state"),
        "--minute-study",
        str(desk.config_path),
    ]
    assert main([*base, "rolling", "--symbol", "AAA"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli["live_authorized"] is False and cli["peers"] == ["BBB", "CCC"]
    assert cli["artifact"] == selection.artifact
    app = create_app(
        lambda: Manager(Store(tmp_path / "daily"), FakeRunner()),
        paper_factory=lambda: desk,
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as http:
        endpoint = "/api/v1/rolling"

        def submit(**changes):
            return http.post(
                endpoint, headers=HEADERS, json={**selection.wire(), **changes}
            )

        good = submit()
        assert good.status_code == 200 and good.json() == cli
        assert submit(artifact="2" * 64).status_code == 409
        assert submit(symbol="XYZ").status_code == 409
        for name in ("config", "state", "threshold", "live", "account", "url"):
            assert submit(**{name: "secret"}).status_code == 422
        assert http.get(endpoint).status_code == 405
    initial = RollingReport.model_validate(cli)
    record = cohort((initial,))
    assert record["decisions_5m"] == 58 and record["decisions_30m"] == 48
    assert record["errors_5m"]["zero"]["mae"] == pytest.approx(
        sum(abs(p.actual_bps) for p in initial.points) / 58
    )
    with pytest.raises(ValueError, match="distinct"):
        cohort((initial, initial))
    with pytest.raises(ValueError, match="Mixed"):
        cohort((initial.model_copy(update={"fee_bps": 20}),))
    prices = list(initial.prices)
    prices[initial.points[0].opened] += 1
    with pytest.raises(ValueError, match="does not reconcile"):
        reconcile(initial.model_copy(update={"prices": tuple(prices)}))
    assert initial.version == "rolling-2" and initial.worker is not None
    assert len(initial.experiments) == 9 - 2 * len(initial.unavailable)
    for invalid in (
        {"version": "rolling-1"},
        {"worker": None},
        {"unavailable": ["catboost"]},
        {"unavailable": ["xgboost"] * 2},
    ):
        with pytest.raises(ValidationError):
            RollingReport.model_validate_json(json.dumps(initial.wire() | invalid))
    historical = initial.wire() | {
        "version": "rolling-1",
        "unavailable": [*initial.unavailable, "catboost"],
    }
    del historical["worker"]
    archive = RollingReport.model_validate_json(json.dumps(historical))
    assert len(archive.experiments) == 11 - 2 * len(archive.unavailable)
    old_peer = archive.model_copy(update={"symbol": initial.peers[0]})
    assert study_identity((archive, old_peer)) == {
        "schema": "paired-forecasts-1",
        "backends": archive.backends,
    }
    assert study_identity((initial,)) == {
        "schema": "paired-forecasts-2",
        "report_version": "rolling-2",
        "worker": initial.worker,
        "build": initial.build,
        "backends": initial.backends,
    }
    with pytest.raises(ValueError, match="Missing"):
        study_identity(())
    for change in (
        {"worker": "0" * 64},
        {"build": "0" * 64},
        {"backends": ("different", "libraries")},
        {"unavailable": ("unknown",)},
    ):
        with pytest.raises(ValueError, match="Mixed"):
            study_identity((initial, initial.model_copy(update=change)))
    for pair in ((initial, old_peer), (old_peer, initial)):
        with pytest.raises(ValueError, match="Mixed"):
            cohort(pair)
    assert (len(initial.points), len(initial.longer.points)) == (58, 48)
    assert initial.blocks[0].training_points == 140
    assert initial.blocks[1].training_points == 163
    assert initial.longer.blocks[1].training_points == 138
    assert all(
        b.trained_through < b.at for b in (*initial.blocks, *initial.longer.blocks)
    )
    assert all(
        x.path.values[-1] == pytest.approx(sum(t.net for t in x.path.deals))
        for x in (*initial.experiments, *initial.longer.policies)
    )
    assert all(
        any(d.first <= t.opened < t.closed <= d.last - 9 for d in initial.dates)
        for x in (*initial.experiments, *initial.longer.policies)
        for t in x.path.deals
    )
    later = rolling(*study(tmp_path / "shocked", shock=True))
    a, b = initial.points[0], later.points[0]
    assert a.actual_bps != b.actual_bps and a.reference == b.reference
    assert (a.correlation, a.cov_bps2, a.support, a.resistance) == (
        b.correlation,
        b.cov_bps2,
        b.support,
        b.resistance,
    )
    assert initial.blocks[0] == later.blocks[0]
    for base_fit, new_fit in zip(initial.experiments, later.experiments, strict=True):
        assert base_fit.long_targets[0] == new_fit.long_targets[0]
        if base_fit.forecasts_bps:
            assert base_fit.forecasts_bps[0] == new_fit.forecasts_bps[0]
    assert initial.longer.points[0].peers == later.longer.points[0].peers
    assert initial.longer.points[0].own == later.longer.points[0].own
    assert initial.longer.points[0].actual_bps != later.longer.points[0].actual_bps
    assert initial.longer.points[-1].peers != later.longer.points[-1].peers
    with (folder / "BBB.csv").open("ab") as file:
        file.write(b"\n")
    with pytest.raises(FoundryError, match="study_digest"):
        rolling(desk, selection)


@pytest.mark.usefixtures("runner")
def test_flat_and_corrupt_contracts(tmp_path, monkeypatch):
    desk, selection = study(tmp_path, flat=True)
    report = rolling(desk, selection)
    assert all(
        x.path.costs == 0 and not x.path.deals
        for x in (*report.experiments, *report.longer.policies)
    )
    flat = cohort((report,))
    assert all(p["break_even_bps"] is None for p in flat["decisions"])
    assert flat["errors_30m"]["zero"]["mae"] == 0.0
    assert all(b.constant_target and not b.support_vectors for b in report.blocks)
    assert all(p.peer_move_bps == 0 and p.correlation[0][0] == 0 for p in report.points)
    with pytest.raises(FoundryError, match="offline_required"):
        rolling(object(), selection)
    for path, value in [
        (("live_authorized",), True),
        (("times", 0), report.wire()["times"][1]),
        (("prices", 0), -1),
        (("points", 0, "opened"), 22),
        (("points", 0, "correlation", 0, 1), -2),
        (("points", 0, "support"), 900),
        (("points", 1, "cov_bps2", 2, 2), -1),
        (("blocks", 0, "first"), 100),
        (("blocks", -1, "count"), 1),
        (("experiments", 1, "forecasts_bps"), None),
        (("experiments", 0, "features"), "peers"),
        (("longer", "policies", 0, "path", "decisions"), 0),
        (("longer", "policies", 0, "features"), "peers"),
    ]:
        data = report.wire()
        obj = data
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
        with pytest.raises(ValidationError):
            RollingReport.model_validate(data)
    for key, expected in [
        ("artifact", "rolling_identity"),
        ("bad", "rolling_contract"),
    ]:
        data = report.wire() | {key: "f" * 64}
        monkeypatch.setattr(Runner, "call", lambda *_, payload=data: payload)
        with pytest.raises(FoundryError, match=expected):
            rolling(desk, selection)
