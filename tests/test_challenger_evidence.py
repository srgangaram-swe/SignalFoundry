"""Check public reports with synthetic runs and verify the released totals."""

import json
import sys
from decimal import Decimal
from itertools import combinations, product
from pathlib import Path

import pytest
from PIL import Image

from foundry_build import boosted_reference as trees
from foundry_build import challenger_plots as plots
from foundry_build.rolling_reference import perfect_timing
from signal_foundry.contracts import ResearchRequest
from tests.test_daily_leaderboard import memory
from tests.test_daily_reference import fixture


def test_fixed_profiles_export_matching_assumptions_once(tmp_path, monkeypatch):
    out = tmp_path / "batch"
    monkeypatch.setattr(sys, "argv", ["profiles", str(out), "--requests"])
    trees.main()
    assert len(list(out.iterdir())) == 12
    for style in trees.STYLES:
        for name in trees.MODELS:
            job = ResearchRequest.model_validate_json(
                (out / f"{style}-{name}.json").read_bytes()
            )
            assert job == trees.profile(name, style)
            assert job.costs.rebalance_days == 5
            assert job.data.bundle_id == trees.BUNDLE and job.data.benchmark == "AAPL"
    with pytest.raises(FileExistsError):
        trees.main()
    with pytest.raises(ValueError, match="comparison model"):
        trees.profile("other", trees.STYLES[0])
    with pytest.raises(ValueError, match="both existing stores"):
        trees.compare(out)


@pytest.mark.parametrize("strategy", trees.STYLES)
def test_export_refuses_incomplete_or_mixed_jobs_and_keeps_ties(strategy):
    reports = [
        fixture(strategy, 5, m).model_copy(
            update={"request": trees.profile(m, strategy)}
        )
        for m in trees.MODELS
    ]
    result = trees.summarize(memory(*reports), strategy)
    assert result["sessions"] == 25 and len(result["scores"]) == 8
    assert all(r["vs_ridge_bps"] == [0.0] * 3 for r in result["scores"])
    assert "cumulative_return" not in json.dumps(result)
    with pytest.raises(ValueError, match="six-job"):
        trees.summarize(memory(*reports[:-1]), strategy)
    with pytest.raises(ValueError, match="Inconsistent"):
        trees.summarize(memory(*reports), "wrong")
    reports[-1] = fixture(strategy, 5, trees.MODELS[-1])
    with pytest.raises(ValueError, match="learner configuration"):
        trees.summarize(memory(*reports), strategy)


@pytest.mark.parametrize("fee", [0, 10, 40])
def test_hindsight_matches_exhaustive_legal_trade_lists(fee):
    # Compare all possible lists of buy and sell timestamps. Crossing the price
    # cap while already holding a share is allowed, but trading there is not.
    for series in product((98, 99, 100, 101), repeat=5):
        legal = [value for value in series if value <= 100]
        totals = [0]
        for count in range(2, len(legal) + 1, 2):
            for chosen in combinations(legal, count):
                buys = sum(chosen[::2])
                sells = sum(chosen[1::2])
                totals.append(10000 * (sells - buys) - fee * (sells + buys))
        assert perfect_timing(series, fee, Decimal(100)) * 10000 == max(totals)
    assert perfect_timing([2, 1], fee, Decimal(10)) == 0
    with pytest.raises(ValueError, match="finite positive"):
        perfect_timing([1, float("nan")], fee, Decimal(10))
    with pytest.raises(ValueError, match="timing assumptions"):
        perfect_timing([1], -1, Decimal(10))


def read(name):
    return json.loads((plots.BASE / f"{name}.json").read_bytes())


def test_released_aggregates_reconcile_fees_counts_and_caps():
    totals = read("rolling")
    research = totals["cohorts"]
    new = research["new_names"]
    assert set(new["symbols"]) == set(research["market_pairs"]["symbols"]) | set(
        research["industries"]["symbols"]
    )
    assert set(new["symbols"]).isdisjoint(research["development"]["symbols"])
    for section in research.values():
        n = len(section["symbols"])
        assert section["starting_usd"] == 500 * n
        h = section["hindsight"]
        assert h["stock_days"] == 4 * n
        assert h["days_at_target_free"] == h["days_at_target"] == 0
        assert h["best_after_fees_usd"] <= h["best_free_usd"] < h["starting_target_usd"]
        assert section["decisions_5m"] == 248 * n
        assert section["decisions_30m"] == 228 * n
        assert section["centered"]["mean_width_bps"] == pytest.approx(
            section["svr"]["mean_width_bps"]
        )
        for item in section["decisions"]:
            assert len(item["by_date_usd"]) == len(totals["dates"]) == 4
            assert sum(item["by_date_usd"]) == pytest.approx(item["net"])
            assert item["gross"] - item["costs"] == pytest.approx(item["net"])
            assert item["net"] - item["costs"] == pytest.approx(item["net_double_cost"])
            assert 0 <= item["wins"] <= item["trades"] <= 50 * n
    for key in (
        "prices",
        "times",
        "deals",
        "artifact",
        "reference",
        "opened",
        "forecasts_bps",
    ):
        assert f'"{key}":' not in json.dumps(totals)
    daily = read("boosted")
    assert daily["family_comparisons"] == trees.PAIRS
    one, two = daily["groups"]
    assert one["hold"] == two["hold"]
    assert one["start"] == two["start"] and one["end"] == two["end"]


def test_aggregate_plot_export_refuses_wrong_context_or_overwrite(
    tmp_path, monkeypatch
):
    out = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", ["render", str(out)])
    plots.main()
    with pytest.raises(FileExistsError):
        plots.main()
    for name, render in (("boosted", plots.daily), ("rolling", plots.rolling)):
        with Image.open(out / f"{name}.png") as im:
            assert im.format == "PNG" and im.width > 1500 and im.height > 1000
            im.verify()
        wrong = Path(tmp_path) / f"{name}.json"
        wrong.write_text(json.dumps(read(name) | {"historical_only": False}))
        with pytest.raises(ValueError, match="Wrong"):
            render(wrong, out / "untrusted.png")
        assert not (out / "untrusted.png").exists()
