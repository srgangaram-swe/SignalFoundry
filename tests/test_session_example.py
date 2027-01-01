"""Use the same synthetic four-day fixture as the workstation test."""

import json

import pytest

from foundry_build import archive_checks
from signal_foundry.leaderboard import rank_daily
from tests.test_daily_leaderboard import curve, memory, study


def test_session_example_matches_the_real_leaderboard(tmp_path, monkeypatch):
    example = archive_checks.BASE / "session-check.json"
    rates, checks = archive_checks.session(example)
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
    assert example.with_suffix(".png").stat().st_size > 20_000


@pytest.mark.parametrize(
    "amount,problem", [(12, "Recheck"), (-99, "Invalid synthetic balance")]
)
def test_reject_changed_fixture_or_insolvent_account(tmp_path, amount, problem):
    data = json.loads((archive_checks.BASE / "session-check.json").read_bytes())
    data["days"][0]["gross"] = amount
    if amount < 0:
        data["opening_usd"] = 100
    source = tmp_path / "altered.json"
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=problem):
        archive_checks.session(source)
