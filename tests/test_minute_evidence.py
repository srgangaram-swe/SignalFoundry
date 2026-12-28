"""Check figure claims and the reference implementation against private fixtures."""

import hashlib
import json

import pytest

from foundry_build import minute_plot, minute_reference
from signal_foundry.boundary import encode
from signal_foundry.trading.local_data import load_plan
from signal_foundry.trading.service import Action, StudyService
from tests.minute_helpers import inputs
from tests.paper_helpers import ROOT


def test_unseen_sessions_are_rebuilt_from_original_minutes(tmp_path):
    path, plan = inputs(tmp_path)
    summary = tmp_path / "result.json"
    service = StudyService(ROOT, tmp_path / "store", path)
    report = service.action(Action(operation="train")).wire()
    summary.write_bytes(encode(report))
    verified = minute_reference.measure(path, summary)
    assert verified["plan"] == plan.identity
    assert verified["decision"] == "NO_GO"
    assert verified["test_dates"] == ["2026-08-07", "2026-08-10"]
    assert verified["instruments"][0]["trades"] == 5
    assert verified["instruments"][0]["net_usd"] == pytest.approx(23.615)
    assert len(verified["instruments"][0]["daily_excess_mae_bps"]) == 2
    assert "intercept" not in json.dumps(verified)
    row = report["status"]["workbench"]["study"]["results"][0]
    row["holdout"]["mae_bps"] += 0.1
    summary.write_bytes(encode(report))
    with pytest.raises(AssertionError):
        minute_reference.measure(path, summary)
    report["status"]["config_identity"] = "d" * 64
    summary.write_bytes(encode(report))
    with pytest.raises(ValueError, match="disagree"):
        minute_reference.measure(path, summary)


def test_reference_never_fills_missing_minutes(tmp_path):
    path, plan = inputs(tmp_path)
    raw = path.parent / "AAA.csv"
    payload = raw.read_bytes().splitlines(keepends=True)
    raw.write_bytes(b"".join(payload[:-1]))
    with pytest.raises(ValueError, match="unverified"):
        minute_reference._grid(raw, plan, plan.digests[0])
    with pytest.raises(ValueError, match="complete traded minutes"):
        minute_reference._grid(raw, plan, hashlib.sha256(raw.read_bytes()).hexdigest())


def test_plot_matches_the_committed_aggregate_only(tmp_path):
    sheet = minute_plot.BASE / "measurements.json"
    record = json.loads(sheet.read_text())
    plan = load_plan(ROOT / "configs/minute-study.example.json")
    assert record["plan"] == plan.identity
    assert sum(row["bars"] for row in record["instruments"]) == 11160
    assert sum(row["holdout"]["count"] for row in record["instruments"]) == 630
    dest = tmp_path / "reference.png"
    minute_plot.render(sheet, dest)
    assert dest.stat().st_size > 20000
    with pytest.raises(FileExistsError):
        minute_plot.render(sheet, dest)
    broken = tmp_path / "other.json"
    row = record["instruments"][0]
    row["trades"] = 1
    broken.write_bytes(encode(record))
    with pytest.raises(ValueError, match="caption"):
        minute_plot.render(broken, dest)
    row["trades"] = 0
    row["holdout"]["mae_bps"] = 0
    broken.write_bytes(encode(record))
    with pytest.raises(ValueError, match="interpretation"):
        minute_plot.render(broken, dest)
