"""Rule timing, cost and stop checks. All generated prices are synthetic."""

import json
from datetime import timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from foundry_build import replay_reference
from signal_foundry.api import create_app
from signal_foundry.boundary import FoundryError, encode
from signal_foundry.cli import main
from signal_foundry.manager import Manager
from signal_foundry.store import Store
from signal_foundry.trading.market_time import MINUTE
from signal_foundry.trading.models import Bar, Limits
from signal_foundry.trading.rehearsal import RULES, replay
from signal_foundry.trading.research import target
from signal_foundry.trading.service import StudyService
from signal_foundry.trading.study import read_replay
from tests.minute_helpers import SESSIONS, inputs
from tests.paper_helpers import ROOT, config
from tests.research_helpers import FakeRunner

DAY = SESSIONS[-1]
NOW = DAY.opening
DEFAULT = config().plan.model_copy(update={"window": 3, "selection_end": NOW})
WIDE = Limits(maximum_order_notional="500", maximum_session_loss="500")


def series(values):
    return tuple(
        Bar(
            at=NOW + i * MINUTE,
            open=str(v),
            close=str(v),
            high=str(v),
            low=str(v),
            volume="12",
        )
        for i, v in enumerate(values)
    )


def test_heldout_clock_and_early_close_have_one_full_minute_lag():
    bars = series(range(10, 55))
    result, short = replay("AAA", bars, SESSIONS, DEFAULT, WIDE)
    assert not short.trades and short.net == 0
    assert result.decisions == 32 and result.missing == 0
    assert len(result.trades) == 1
    trip = result.trades[0]
    assert trip.entry == NOW + 4 * MINUTE
    assert trip.exit == DAY.closing - timedelta(minutes=10)
    assert trip.reason == "close"
    assert trip.gross == 31 and trip.cost == 0.059 and trip.net == 30.941
    assert result.net == result.passive_net == trip.net
    assert result.double_cost_net == pytest.approx(31 - 2 * 0.059)
    assert result.triple_cost_net == pytest.approx(31 - 3 * 0.059)
    # The latest close in the processing minute cannot change that entry.
    moved = series([10, 11, 12, 1, *range(14, 55)])
    changed = replay("AAA", moved, SESSIONS, DEFAULT, WIDE)[0]
    assert changed.trades[0].entry == trip.entry
    assert changed.trades[0].exit == trip.entry + MINUTE
    assert changed.trades[0].reason == "signal"


def test_equal_threshold_fails_closed_and_exchange_dates_do_not_mix():
    assert (
        target((Decimal(999), Decimal(1001)), candidate="momentum", threshold_bps=10)
        == 0
    )
    assert (
        target(
            (Decimal(1001), Decimal(999)), candidate="mean_reversion", threshold_bps=10
        )
        == 0
    )
    future = series([40] * 45)
    prior = tuple(
        b.model_copy(update={"at": b.at - timedelta(days=3)})
        for b in series(range(10, 55))
    )
    for result in replay("AAA", prior + future, SESSIONS, DEFAULT, WIDE):
        assert result.decisions == 32 and not result.trades
        assert result.passive_net == -0.08


@pytest.mark.parametrize(
    "index,kind,expected",
    [
        (1, "missing", None),
        (4, "zero", None),
        (5, "missing", "gap"),
        (35, "zero", "gap"),
    ],
)
def test_missing_boundaries_and_gaps_never_invent_a_fill(index, kind, expected):
    original = list(series(range(10, 55)))
    if kind == "zero":
        original[index] = original[index].model_copy(update={"volume": Decimal(0)})
    else:
        del original[index]
    result = replay("AAA", tuple(original), SESSIONS, DEFAULT, WIDE)[0]
    assert result.halted == expected
    assert result.missing > 0
    if expected:
        assert result.open_since == NOW + 4 * MINUTE
        assert result.net == 0 and not result.trades
    else:
        assert result.trades[0].entry > NOW + 4 * MINUTE
    assert (result.passive_net is None) == (index in (4, 35))


def test_exposure_order_budget_and_exit_failure_remain_separate():
    bars = series([50, 52, 54, 51, 49, 49, 51, 53, 51] * 5)
    blocked = replay(
        "AAA", bars, SESSIONS, DEFAULT, Limits(maximum_order_notional="1")
    )[0]
    assert blocked.size_blocks > 0 and not blocked.budget_blocks and not blocked.trades
    for cap in (1, 2, 3):
        result = replay("AAA", bars, SESSIONS, DEFAULT, Limits(max_orders=cap))[0]
        assert len(result.trades) == cap // 2 and result.budget_blocks > 0
        assert result.open_since is None
    halt = replay(
        "AAA",
        series(range(10, 55)),
        SESSIONS,
        DEFAULT,
        Limits(maximum_order_notional="15"),
    )[0]
    assert halt.halted == "exit_limit" and halt.open_since == NOW + 4 * MINUTE
    assert not halt.trades
    loss = replay("AAA", bars, SESSIONS, DEFAULT, Limits(maximum_session_loss="0.001"))[
        0
    ]
    assert loss.halted == "loss_limit" and loss.open_since == NOW + 4 * MINUTE
    assert not loss.trades


@settings(max_examples=60, deadline=1500)
@given(st.lists(st.integers(10, 500), min_size=45, max_size=45))
def test_differential_full_path_against_simple_window_scans(values):
    bars = series(values)
    for candidate, result in zip(
        RULES,
        replay(
            "AAA",
            bars,
            SESSIONS,
            DEFAULT,
            Limits(maximum_order_notional="500", maximum_session_loss="1000"),
        ),
        strict=True,
    ):
        expected = []
        entry = None
        cash = Decimal(0)
        for i in range(4, 36):
            paid = bars[i].open
            if entry is not None and cash + paid <= -1000:
                break
            active = i < 35 and target(
                tuple(b.close for b in bars[i - 4 : i - 1]),
                candidate=candidate,
                threshold_bps=10,
            )
            if active and entry is None:
                entry = bars[i]
                cash -= paid * Decimal("1.001")
                if cash + paid <= -1000:
                    break
            elif not active and entry:
                expected.append((entry.at, bars[i].at))
                cash += paid * Decimal("0.999")
                entry = None
                if cash <= -1000:
                    break
        assert [(t.entry, t.exit) for t in result.trades] == expected
        assert result.net == pytest.approx(
            float(cash + (entry.open * Decimal("1.001") if entry else 0))
        )
        assert result.drawdown <= 0
        assert (
            result.triple_cost_net
            <= result.double_cost_net
            <= result.net
            <= result.gross
        )


def test_cli_api_and_reference_share_only_checked_derivatives(tmp_path, capsys):
    plan_file, plan = inputs(tmp_path)
    plan = plan.model_copy(update={"window": 20})
    plan_file.write_bytes(encode(plan.wire()))
    state = tmp_path / "store"
    options = [
        "--root",
        str(ROOT),
        "--state",
        str(state),
        "--minute-study",
        str(plan_file),
    ]
    assert main([*options, "rehearsal"]) == 1
    assert "study_missing" in capsys.readouterr().err
    assert main([*options, "study"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert main([*options, "rehearsal"]) == 0
    payload = capsys.readouterr().out
    value = json.loads(payload)
    assert value["artifact"] == result["artifact"]
    assert value["simulation"]["order_authorized"] is False
    for token in (
        "broker_id",
        "client_order_id",
        "volume",
        "account_digest",
        "model_identity",
        str(tmp_path),
    ):
        assert token not in payload
    service = StudyService(ROOT, state, plan_file)
    assert read_replay(ROOT, service.state, plan).wire() == value
    manager = Manager(Store(tmp_path / "daily"), FakeRunner())
    url = "/api/v1/paper/rehearsal"
    with TestClient(
        create_app(lambda: manager, paper_factory=lambda: service),
        base_url="http://127.0.0.1:8765",
    ) as http:
        assert http.get(url).json() == value
        assert (
            http.get(url, headers={"Origin": "https://foreign.invalid"}).status_code
            == 403
        )
        assert http.post(url).status_code in {403, 405, 415}
    with TestClient(
        create_app(lambda: Manager(Store(tmp_path / "empty"), FakeRunner())),
        base_url="http://127.0.0.1:8765",
    ) as http:
        assert http.get(url).status_code == 409
    path = tmp_path / "output.json"
    path.write_text(payload)
    assert len(replay_reference.verify(tmp_path, path)) == 6
    value["simulation"]["results"][0]["net"] = 100
    path.write_bytes(encode(value))
    with pytest.raises(ValueError, match="cash-flow"):
        replay_reference.verify(tmp_path, path)
    (tmp_path / "AAA.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity"):
        replay_reference.verify(tmp_path, path)
    with pytest.raises(FoundryError, match="study_identity"):
        read_replay(
            ROOT, service.state, plan.model_copy(update={"symbols": ("X", "B", "C")})
        )
    with pytest.raises(ValidationError):
        Limits(max_orders=1001)
