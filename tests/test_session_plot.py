"""Use the same synthetic four-day fixture as the workstation test."""

import json
import sys

import pytest
from PIL import Image

from foundry_build import session_plot
from signal_foundry.leaderboard import rank_daily
from tests.test_daily_leaderboard import curve, memory, study


def test_session_plot_matches_the_real_leaderboard_and_checked_image(
    tmp_path, monkeypatch
):
    example = session_plot.BASE / "session-check.json"
    rates, checks = session_plot.observations(example)
    assert rates == pytest.approx([2, 5, -1100 / 535.5, 0])
    assert checks == [24.5, 22.75, -1.0]
    # Convert each simulated close, including the idle day, to cumulative returns.
    report = study()
    profiles = (
        curve("ridge", [0.02, 0.071, 0.049, 0.049]),
        curve("historical_mean", [0, 0, 0, 0], False),
        curve("momentum_baseline", [0, 0, 0, 0], False),
    )
    cohort = rank_daily(memory(report.model_copy(update={"tables": profiles}))).cohorts[
        0
    ]
    active = cohort.scores[0]
    assert (active.two_percent_days, active.target_days) == (2, 1)
    assert active.net * 500 == pytest.approx(checks[0])
    output = tmp_path / "example.png"
    monkeypatch.setattr(sys, "argv", ["session_plot", str(output)])
    session_plot.main()
    for path in (output, example.with_suffix(".png")):
        with Image.open(path) as image:
            assert image.format == "PNG" and image.width >= 2000 and image.height >= 880
            image.verify()
    with pytest.raises(FileExistsError):
        session_plot.main()


@pytest.mark.parametrize(
    "amount,problem", [(12, "Recheck"), (-99, "Invalid synthetic balance")]
)
def test_reject_changed_fixture_or_insolvent_account(tmp_path, amount, problem):
    data = json.loads((session_plot.BASE / "session-check.json").read_bytes())
    data["days"][0]["gross"] = amount
    if amount < 0:
        data["opening_usd"] = 100
    source = tmp_path / "altered.json"
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=problem):
        session_plot.observations(source)
