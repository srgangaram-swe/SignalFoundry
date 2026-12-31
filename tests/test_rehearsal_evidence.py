"""Check the public, aggregate-only evidence and its offline reproduction."""

import json
from decimal import Decimal

import pytest

from foundry_build import archive_checks, replay_reference
from signal_foundry.boundary import encode
from signal_foundry.trading.local_data import load_plan
from signal_foundry.trading.service import configuration
from tests.paper_helpers import ROOT


def test_verified_examples_and_daily_costs(tmp_path):
    sheet = (archive_checks.EVIDENCE / "rehearsal") / "measurements.json"
    record = json.loads(sheet.read_bytes())
    plans = [
        load_plan(ROOT / f"configs/minute-{name}.example.json")
        for name in ("study", "rehearsal")
    ]
    assert [plan.identity for plan in plans] == record["plans"]
    check = configuration(ROOT / "configs/paper-observation.example.json")
    assert check.account_digest == "0" * 64 and not check.enabled
    assert check.plan.symbols == plans[1].symbols
    assert check.plan.selection_end == plans[1].selection_end
    assert check.plan.end == plans[1].end
    assert plans[0].sessions == plans[1].sessions
    assert sum(r["closed"] for r in record["results"]) == 259
    assert sum(r["size_blocks"] for r in record["results"]) == 709
    for row in record["results"]:
        assert "trades" not in row and "account_digest" not in row
        assert row["triple_cost_net"] <= row["double_cost_net"] <= row["net"]
        assert row["net"] == pytest.approx(sum(row["net_by_date"].values()))
        assert row["net"] == pytest.approx(row["gross"] - row["costs"])
    for path, plan in zip(
        ("intraday/measurements.json", "rehearsal/forecast.json"), plans, strict=True
    ):
        forecasts = json.loads(
            ((archive_checks.EVIDENCE / "rehearsal").parent / path).read_bytes()
        )
        assert forecasts["plan"] == plan.identity
        assert forecasts["decision"] == "NO_GO"
        assert [r["symbol"] for r in forecasts["instruments"]] == list(plan.symbols)
        for r in forecasts["instruments"]:
            assert r["bars"] == 3720
            assert r["holdout"]["count"] == 210 and r["trades"] == 0
            assert r["holdout"]["zero_mae_bps"] < r["holdout"]["mae_bps"]
    assert archive_checks.replay(sheet) == record["results"]
    assert (sheet.parent / "net-result.png").stat().st_size > 30_000
    changed = tmp_path / "other.json"
    record["results"][8]["budget_blocks"] = 1
    changed.write_bytes(encode(record))
    with pytest.raises(ValueError, match="caption"):
        archive_checks.replay(changed)
    record["results"][8]["net"] = 1
    changed.write_bytes(encode(record))
    with pytest.raises(ValueError, match="balance"):
        archive_checks.replay(changed)


def test_independent_reference_checks_signed_costs_and_execution_time():
    # A single upward move in the eligible 20 closes buys at 09:51.
    # The rolling window clears it at 09:52 when price returns to ten.
    plan = {
        "sessions": [{"date": "2026-08-03", "open": "09:30", "close": "10:15"}],
        "selection_end": "2026-08-03T13:30:00Z",
    }
    bars = {
        f"2026-08-03 {i//60:02d}:{i%60:02d}:00": (
            Decimal(10),
            Decimal(11 if i == 589 else 10),
            Decimal(1),
        )
        for i in range(570, 615)
    }
    trade = {
        "entry": "2026-08-03T13:51:00Z",
        "exit": "2026-08-03T13:52:00Z",
        "gross": 0,
        "cost": 0.02,
        "net": -0.02,
        "reason": "signal",
    }
    row = {
        "rule": "momentum",
        "trades": [trade],
        "size_blocks": 0,
        "budget_blocks": 0,
        "decisions": 15,
        "missing": 0,
        "halted": None,
        "open_since": None,
        "gross": 0,
        "turnover": 20,
        "costs": 0.02,
        "net": -0.02,
        "passive_net": -0.02,
        "double_cost_net": -0.04,
        "triple_cost_net": -0.06,
        "drawdown": -0.02,
    }
    result = replay_reference.check(plan, bars, row)
    assert result["closed"] == 1
    assert result["net_by_date"] == {"2026-08-03": -0.02}
    with pytest.raises(ValueError, match="exit"):
        replay_reference.check(plan, bars, {**row, "trades": []})
    with pytest.raises(ValueError, match="Inconsistent|inconsistent"):
        replay_reference.check(plan, bars, {**row, "missing": 1})
    trade["reason"] = "close"
    with pytest.raises(ValueError, match="cause"):
        replay_reference.check(plan, bars, row)
