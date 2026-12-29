"""Reproduce the independent reference using generated local bars only."""

import json
import sys
from functools import partial

import pytest
from PIL import Image

from foundry_build import return_plot, return_reference
from signal_foundry.boundary import encode
from signal_foundry.cli import main
from tests import minute_helpers
from tests.paper_helpers import ROOT


def test_reference_checks_cash_fills_calendar_and_calibration(
    tmp_path, monkeypatch, capsys
):
    # Each block contains a full validation session before two held-out dates.
    # Entry and exit prices remain inside the order budget for the entire run.
    real_bars = minute_helpers.bars
    monkeypatch.setattr(
        minute_helpers, "bars", lambda i: real_bars(i - 60, reverse=False)
    )
    plan_file, plan = minute_helpers.inputs(tmp_path)
    plan_file.write_bytes(encode(plan.model_copy(update={"window": 20}).wire()))
    args = [
        "--root",
        str(ROOT),
        "--state",
        str(tmp_path / "state"),
        "--minute-study",
        str(plan_file),
    ]
    assert main([*args, "study"]) == 0
    capsys.readouterr()
    for symbol in plan.symbols:
        assert main([*args, "backtest", "--symbol", symbol]) == 0
        (tmp_path / f"{symbol}.json").write_text(capsys.readouterr().out)
    monkeypatch.setattr(sys, "argv", ["reference", str(tmp_path)])
    return_reference.main()
    study = json.loads(capsys.readouterr().out)
    assert study["historical_only"]
    assert len(study["results"]) == 3
    for offset, row in enumerate(study["results"]):
        assert len(row["validation"]) == 1
        assert row["validation"][0]["net"]["momentum"] > 0
        ridge, trend, reversion, *_ = row["results"]
        assert ridge["round_trips"] == 4
        assert trend["round_trips"] == 2
        entry, exit_price = 81 + offset, 95 + offset
        assert trend["net"] == pytest.approx(28 - 2 * (entry + exit_price) * 0.001)
        assert reversion["active_days"] == 0
        assert trend["gross"] > trend["net"] > trend["double_cost_net"]
    report = tmp_path / "AAA.json"
    tape = json.loads(report.read_bytes())
    verify = partial(return_reference.verify, tmp_path)
    tape["runs"][1]["daily"][0]["costs"] += 1
    report.write_bytes(encode(tape))
    with pytest.raises(ValueError, match="price path"):
        verify()
    tape["calibration"]["validation"][0]["band_bps"] += 1
    report.write_bytes(encode(tape))
    with pytest.raises(ValueError, match="different windows"):
        verify()
    with (tmp_path / "AAA.csv").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="identity changed"):
        verify()


def test_reviewed_aggregate_reconciles_and_plot_has_readable_dimensions(
    tmp_path, monkeypatch
):
    source = return_plot.BASE / "returns.json"
    rows, ceilings = return_plot.observations(source)
    assert len(rows) == 24 and len(ceilings) == 6
    totals = rows.groupby("version")[["trades", "pct"]].sum()
    assert totals.loc["Original", "trades"] == 485
    assert totals.loc["Selective", "trades"] == 38
    assert totals.loc["Original", "pct"] * 5 == pytest.approx(-28.9200454)
    assert totals.loc["Selective", "pct"] * 5 == pytest.approx(-1.726162)
    assert 0 < ceilings["ceiling"].max() < 0.8
    output = tmp_path / "plot.png"
    monkeypatch.setattr(sys, "argv", ["plot", str(output)])
    return_plot.main()
    for path in (output, source.with_suffix(".png")):
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.width > 1900 and image.height > 940
            image.verify()
    changed = tmp_path / "changed.json"
    evidence = json.loads(source.read_bytes())
    evidence["results"][-1]["results"][1]["target_days"] = 1
    changed.write_bytes(encode(evidence))
    with pytest.raises(ValueError, match="Revisit interpretation"):
        return_plot.observations(changed)
    with pytest.raises(FileExistsError):
        return_plot.main()
