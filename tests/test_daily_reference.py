"""Check matched holding periods, cost attribution and daily figure exports."""

import json
import sys
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from foundry_build import daily_plot, daily_reference
from signal_foundry.boundary import FoundryError
from signal_foundry.contracts import ResearchRequest
from signal_foundry.worker_alpha import _passive_reference, table
from tests.research_helpers import evidence
from tests.test_daily_leaderboard import memory


def test_passive_universe_is_known_at_first_decision_and_exit_includes_lag(monkeypatch):
    dates = pd.Series(pd.date_range("2026-01-05", periods=4))
    panel = pd.DataFrame(
        {"date": [dates[0]] * 3 + [dates[2]], "symbol": ["BENCH", "Z", "A", "LATE"]}
    )

    def ledger(actual, weights, request, *, single_hold_days):
        assert actual is panel
        assert single_hold_days == 2
        assert weights.symbol.tolist() == ["A", "Z"]
        assert weights.target_weight.tolist() == [0.5, 0.5]
        assert weights.date.tolist() == [dates[0], dates[0]]
        return SimpleNamespace(
            equity_curve=pd.DataFrame(
                {
                    "date": dates,
                    "gross_exposure": [0, 1, 1, 0],
                    "equity": [1000000, 1100000, 1000000, 900000],
                }
            )
        )

    monkeypatch.setattr("signal_foundry.worker_alpha._backtest", ledger)
    result = _passive_reference(panel, dates, ResearchRequest())
    assert result.rows[-1][1] == pytest.approx(-0.1)
    with pytest.raises(FoundryError, match="passive_calendar"):
        _passive_reference(panel, dates[:2], ResearchRequest())
    with pytest.raises(FoundryError, match="passive_calendar"):
        _passive_reference(panel, dates.iloc[[0, 2, 1, 3]], ResearchRequest())


def test_paired_blocks_are_reproducible_and_keep_constant_differences():
    interval = daily_reference.paired_interval
    assert interval(np.full(47, 0.001)) == pytest.approx([10, 10, 10])
    alternating = np.tile([0.025, -0.025], 100)
    assert interval(alternating) == pytest.approx([0, 0, 0])
    varied = np.linspace(-0.01, 0.02, 121)
    low, mid, high = interval(varied)
    assert low < mid < high and mid == pytest.approx(50)
    assert interval(varied) == [low, mid, high]
    for bad in (np.zeros(10), np.zeros(2049), np.full(20, np.nan)):
        with pytest.raises(ValueError):
            interval(bad)


def fixture(strategy, schedule, model):
    parameters = (
        [{"name": "n_estimators", "value": 24}] if model == "random_forest" else []
    )
    req = ResearchRequest.model_validate_json(
        json.dumps(
            {
                "data": {
                    "kind": "bundle",
                    "benchmark": "AAPL",
                    "bundle_id": daily_reference.BUNDLE,
                },
                "model": {"name": model, "parameters": parameters},
                "strategy": strategy,
                "costs": {"rebalance_days": schedule},
            }
        )
    )
    models = [model, *req.baselines]
    reports = []
    for name in ["passive_reference", *["equity_" + m for m in models]]:
        path = pd.DataFrame(
            {
                "date": [
                    (date(2020, 1, 1) + timedelta(days=i)).isoformat()
                    for i in range(25)
                ],
                "cumulative_return": np.linspace(
                    0, 0.1 if name == "passive_reference" else -0.2, 25
                ),
                "gross_exposure": np.ones(25),
            }
        )
        reports.append(
            table(name, path, dict.fromkeys(path.columns, "test"), "Test equity")
        )
    for name, keys in [
        ("learning", ["training_warning_count"]),
        (
            "comparison",
            ["average_turnover", "average_gross_exposure", "transaction_cost_impact"],
        ),
    ]:
        frame = pd.DataFrame({"model": models, **dict.fromkeys(keys, 0)})
        reports.append(
            table(name, frame, dict.fromkeys(frame.columns, "test"), "Test metrics")
        )
    return evidence(req).model_copy(update={"tables": tuple(reports)})


def test_full_comparison_requires_all_eight_profiles_and_exports_no_observations():
    reports = [
        fixture(s, d, m)
        for s, d in sorted(daily_reference.GRID)
        for m in (
            sorted(daily_reference.MODELS) if (s, d) == ("long_short", 5) else ["ridge"]
        )
    ]
    data = daily_reference.summarize(memory(*reports))
    assert len(data["groups"]) == 4
    assert sum(len(g["scores"]) for g in data["groups"]) == 16
    assert "job_id" not in json.dumps(data)
    for g in data["groups"]:
        assert g["hold"]["return_net"] == pytest.approx(0.1)
        for row in g["scores"]:
            assert row["return_net"] == pytest.approx(-0.2)
            assert row["vs_hold_bps"][2] < 0
    with pytest.raises(ValueError, match="eight"):
        daily_reference.summarize(memory(*reports[:-1]))
    with pytest.raises(ValueError, match="profile"):
        daily_reference.check_profile(ResearchRequest())


def test_inspected_daily_plot_stays_consistent_with_the_published_table(
    tmp_path, monkeypatch
):
    source = daily_plot.BASE / "daily.json"
    points = daily_plot.observations(source)
    assert len(points) == 18
    assert points.high.max() < 5
    assert (
        points.loc[points.policy == "Hold", "net"].min()
        > points.loc[points.policy != "Hold", "net"].max()
    )
    out = tmp_path / "daily.png"
    monkeypatch.setattr(sys, "argv", ["daily", str(out)])
    daily_plot.main()
    for file in (out, source.with_suffix(".png")):
        with Image.open(file) as image:
            assert image.width >= 1800 and image.height >= 1250
            image.verify()
    changed = json.loads(source.read_bytes())
    changed["groups"][0]["scores"][0]["days_at_target"] = 1
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="interpretation"):
        daily_plot.observations(wrong)
