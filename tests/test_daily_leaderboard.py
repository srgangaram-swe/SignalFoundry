"""Ranking must not silently mix unlike daily tests or hide inactive days."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from signal_foundry.api import create_app
from signal_foundry.boundary import FoundryError
from signal_foundry.contracts import (
    Column,
    EvidenceTable,
    JobState,
    ModelChoice,
    ResearchRequest,
)
from signal_foundry.leaderboard import Cohort, rank_daily
from signal_foundry.manager import Manager
from signal_foundry.store import Store
from tests.research_helpers import FakeRunner, evidence


def curve(name, returns, active=True):
    return EvidenceTable(
        name="equity_" + name,
        columns=tuple(
            Column(name=label, unit="test")
            for label in ("date", "cumulative_return", "gross_exposure")
        ),
        rows=tuple(
            (f"2025-01-0{i+1}", r, float(active)) for i, r in enumerate(returns)
        ),
        description="Synthetic fixture",
        total_rows=len(returns),
    )


def study(model="ridge", net=0.06, seed=42):
    request = ResearchRequest(model=ModelChoice(name=model), seed=seed)
    return evidence(request).model_copy(
        update={
            "tables": (
                curve(model, [0.0, 0.05, net]),
                curve("historical_mean", [0.0, 0.0, 0.0], False),
                curve("momentum_baseline", [0.0, 0.02, -0.02]),
            )
        }
    )


def memory(*reports):
    inventory = {f"{i:064x}": r for i, r in enumerate(reports)}
    jobs = [SimpleNamespace(job_id=k, state=JobState.SUCCEEDED) for k in inventory]
    jobs.append(SimpleNamespace(state=JobState.RUNNING))
    return SimpleNamespace(
        list=lambda: SimpleNamespace(jobs=jobs), evidence=inventory.__getitem__
    )


def test_cumulative_daily_gains_are_ratios_rank_ties_and_idle_days():
    results = rank_daily(
        memory(study(), study("huber"), study("linear", 0.04), study())
    )
    (group,) = results.cohorts
    assert results.checked == 4 and results.omitted == 0
    assert group.sessions == 3 and len(group.scores) == 5
    assert [s.rank for s in group.scores] == [1, 1, 3, 4, None]
    assert [s.model for s in group.scores[:2]] == ["huber", "ridge"]
    assert group.scores[0].target_days == 1
    assert group.scores[0].two_percent_days == 1
    assert group.scores[3].two_percent_days == 1
    assert group.scores[3].target_days == 0
    assert group.scores[-1].two_percent_days == 0
    assert group.scores[0].best_day == pytest.approx(0.05)
    assert group.scores[2].drawdown == pytest.approx(1.04 / 1.05 - 1)
    assert group.scores[3].worst_day == pytest.approx(0.98 / 1.02 - 1)
    assert group.scores[-1].invested_days == 0 and group.scores[-1].baseline


@pytest.mark.parametrize(
    ("path", "two", "five"),
    [
        ([0.02, 0.0404, 0.09242], 3, 1),  # 2%, 2%, 5% compounded
        ([-0.20, -0.184, -0.1432], 2, 1),  # smaller denominator after loss
        ([0.019999999, 0.019999999, 0.019999999], 0, 0),
        ([0.049999999, 0.049999999, 0.049999999], 1, 0),
        ([0.5, 0.52, 0.52], 1, 1),  # a change of 0.02 here is only 1.33%
    ],
)
def test_net_thresholds_use_each_opening_balance_for_model_and_hold(path, two, five):
    exp = study()
    hold = curve("hold", path).model_copy(update={"name": "passive_reference"})
    updated = exp.model_copy(
        update={"tables": (curve("ridge", path), *exp.tables[1:], hold)}
    )
    (group,) = rank_daily(memory(updated)).cohorts
    row = next(s for s in group.scores if s.model == "ridge")
    for item in (row, group.passive):
        assert item is not None
        assert item.two_percent_days == two and item.target_days == five


@pytest.mark.parametrize(
    "column,value",
    [("two_percent_days", 0), ("two_percent_days", 4), ("invested_days", 4)],
)
def test_reject_impossible_counts_even_if_each_fits_global_limit(column, value):
    (group,) = rank_daily(memory(study())).cohorts
    payload = group.model_dump()
    payload["scores"][0][column] = value
    with pytest.raises(ValueError, match="Inconsistent daily counts"):
        Cohort.model_validate(payload)


def test_no_cherry_picking_conflicting_repeats_or_cross_environment_rankings():
    with pytest.raises(FoundryError, match="ranking_conflict"):
        rank_daily(memory(study(), study(net=0.6)))
    groups = rank_daily(
        memory(
            study(),
            study("huber", seed=4),
            study().model_copy(update={"code_hash": "f" * 64}),
            study().model_copy(update={"data_identity": "demo:another"}),
        )
    )
    assert len(groups.cohorts) == 4
    assert all(len(g.scores) == 3 for g in groups.cohorts)
    assert rank_daily(memory(*[study() for _ in range(10)])).checked == 8


def test_display_parameters_and_isolate_the_rebalance_interval():
    report = study()
    request = report.request
    alternate = request.model_copy(
        update={
            "costs": request.costs.model_copy(update={"rebalance_days": 20}),
            "model": ModelChoice.model_validate(
                {"name": "ridge", "parameters": ({"name": "alpha", "value": 2},)}
            ),
        }
    )
    other = report.model_copy(update={"request": alternate})
    board = rank_daily(memory(report, other))
    assert [c.rebalance_days for c in board.cohorts] == [5, 20]
    assert board.cohorts[1].scores[0].parameters == alternate.model.parameters
    assert not board.cohorts[1].scores[1].parameters


def test_verify_the_unranked_passive_reference_across_all_jobs():
    def followed(report, returns):
        hold = curve("hold", returns).model_copy(update={"name": "passive_reference"})
        return report.model_copy(update={"tables": (*report.tables, hold)})

    path = [0.0, -0.08, 0.16]
    control = followed(study(), path)
    twin = followed(study("huber"), path)
    result = rank_daily(memory(control, twin))
    assert result.cohorts[0].passive.net == pytest.approx(0.16)
    assert result.cohorts[0].passive.rank is None
    assert result.cohorts[0].passive.two_percent_days == 1
    assert len(result.cohorts[0].scores) == 4
    for invalid in (study(), followed(study("lasso"), [0, 0, 0])):
        with pytest.raises(FoundryError, match="ranking_conflict"):
            rank_daily(memory(control, invalid))
    assert rank_daily(memory(followed(study(), [0, 0]))).omitted == 1


def test_omit_truncated_malformed_and_incomparable_paths():
    good = study()
    first = good.tables[0]
    cases = [
        first.model_copy(update={"total_rows": 4}),
        first.model_copy(update={"rows": (first.rows[0],) * 3}),
        curve("ridge", [0.0, -1.0, 0.1]),
        curve("ridge", [None, 0.0, 0.1]),
        curve("ridge", [0.0, 0.2]),
    ]
    broken = [good.model_copy(update={"tables": (t, *good.tables[1:])}) for t in cases]
    result = rank_daily(memory(*broken, evidence()))
    assert result.omitted == 6 and not result.cohorts


def test_daily_board_api_starts_empty(tmp_path):
    app = create_app(lambda: Manager(Store(tmp_path / "store"), FakeRunner()))
    with TestClient(app, base_url="http://127.0.0.1:8765") as http:
        body = http.get("/api/v1/daily-leaderboard").json()
        assert (
            body["cohorts"] == []
            and body["checked"] == 0
            and not body["live_authorized"]
        )
