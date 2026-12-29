"""Independent math for the daily target, validation split and execution cost."""

import json
import math
import random
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from signal_foundry.api import create_app
from signal_foundry.boundary import FoundryError
from signal_foundry.capital import entry
from signal_foundry.cli import main
from signal_foundry.manager import Manager
from signal_foundry.store import Store
from signal_foundry.trading.backtest import BacktestRequest, _compare, _run, run
from signal_foundry.trading.local_data import local_bars
from signal_foundry.trading.market_time import MINUTE
from signal_foundry.trading.models import Limits
from signal_foundry.trading.rehearsal import RoundTrip
from signal_foundry.trading.selection import _Band, calibrate, challengers
from signal_foundry.trading.service import StudyService
from signal_foundry.trading.session_returns import daily, dates
from signal_foundry.trading.store import Journal
from signal_foundry.trading.study import require_study, train
from tests.minute_helpers import SESSIONS, bars, inputs
from tests.paper_helpers import ROOT
from tests.research_helpers import FakeRunner
from tests.test_research_api import HEADERS

FEE = Decimal("0.001")
WIDE = Limits(maximum_order_notional="500", maximum_session_loss="500")


def test_online_p90_against_full_sort_on_every_prefix(tmp_path):
    _, plan = inputs(tmp_path)
    rng = random.Random(75861)
    band = _Band()
    prefix = []
    with pytest.raises(FoundryError, match="backtest_gap"):
        band.threshold(plan)
    for _ in range(480):
        value = Decimal(rng.randint(-900, 900)) / 10
        prefix.append(math.ceil(abs(value)))
        band.add(value)
        k = math.ceil(9 * len(prefix) / 10)
        assert band.count == len(prefix)
        assert band.threshold(plan) == max(30, sorted(prefix)[k - 1])


def test_calibration_excludes_test_and_future_validation_prices(tmp_path):
    _, plan = inputs(tmp_path)
    tape = bars()
    calibration = calibrate(plan, SESSIONS, tape, WIDE, FEE)
    assert calibration == calibrate(plan, SESSIONS, bars(0, False), WIDE, FEE)
    assert len(calibration.validation) == 1
    assert calibration.validation[0].training_days == 3
    revised = bars(-50, False)
    before = 3 * 45
    alternate = tape[:before] + revised[before:]
    moved = calibrate(plan, SESSIONS, alternate, WIDE, FEE)
    assert moved.validation[0].band_bps == calibration.validation[0].band_bps
    assert moved.band_bps != calibration.band_bps
    with pytest.raises(FoundryError, match="backtest_gap"):
        calibrate(plan, SESSIONS, tape[1:], WIDE, FEE)
    with pytest.raises(FoundryError, match="backtest_gap"):
        calibrate(plan, SESSIONS, tape[:before] + tape[before + 1 :], WIDE, FEE)


def test_no_peeking_at_processing_bar_or_later_prices(tmp_path):
    _, plan = inputs(tmp_path)
    base = bars()
    c = calibrate(plan, SESSIONS, base, WIDE, FEE)
    days = SESSIONS[4:]
    m = days[0].opening

    def project(rows):
        return challengers(plan, days, {r.at: r for r in rows}, WIDE, FEE, c)

    data = list(base)
    # Trigger a large trailing deviation at minute 2. The time-3 close is
    # unavailable for the minute-4 fill. Future exits can legitimately differ.
    i = 4 * 45
    data[i + 2] = data[i + 2].model_copy(
        update={"close": Decimal("132"), "high": Decimal("132")}
    )
    initial = project(data)
    data[i + 3] = data[i + 3].model_copy(
        update={"close": Decimal("92"), "low": Decimal("92")}
    )
    changed = project(data)
    for books in (initial, changed):
        trade = books["selective_momentum"].trades[0]
        assert trade.entry == m + 4 * MINUTE
        assert trade.exit > trade.entry
    assert (
        initial["selective_reversion"].trades != changed["selective_reversion"].trades
    )


def test_independent_arithmetic_daily_cash_and_price_ceiling():
    times = {b.at: n for n, b in enumerate(bars())}
    prices = tuple(b.open for b in bars())
    frames = dates(SESSIONS, times, prices, WIDE, FEE, 3)
    assert frames[0].upper_usd == 44 and frames[-1].upper_usd == 0
    trips = tuple(
        RoundTrip(
            entry=day.opening + 4 * MINUTE,
            exit=day.opening + 35 * MINUTE,
            gross=31,
            cost=0.279,
            net=30.721,
            reason="close",
        )
        for day in SESSIONS[:2]
    )
    result = _run("momentum", trips, times, prices, WIDE, FEE, 100, 0, 0, frames)
    assert result.values[4] == pytest.approx(-0.124)
    assert result.values[5] == pytest.approx(0.876)
    assert result.values[35] == pytest.approx(30.721)
    first, second, *inactive = result.daily
    assert first.pct == pytest.approx(100 * 30.721 / 500)
    assert first.reached and second.reached
    assert second.pct == pytest.approx(100 * 30.721 / 530.721)
    assert second.opening_equity == pytest.approx(530.721)
    assert first.exposed_minutes == 31
    assert len(inactive) == 4 and all(d.net == 0 and not d.reached for d in inactive)
    assert not inactive[-1].possible
    assert result.deals[-1].cumulative == result.values[-1]
    assert result.costs == pytest.approx(0.558)

    def broken(values):
        return _run("momentum", values, times, prices, WIDE, FEE, 1, 0, 0, frames)

    with pytest.raises(FoundryError, match="backtest_overlap"):
        broken(trips[::-1])
    with pytest.raises(FoundryError, match="backtest_divergence"):
        broken((trips[0].model_copy(update={"net": 10}),))
    with pytest.raises(FoundryError, match="backtest_balance"):
        daily(frames, trips, times, prices, WIDE, FEE, [0.0] * len(prices))
    with pytest.raises(FoundryError, match="backtest_overnight"):
        daily(
            frames,
            (trips[0].model_copy(update={"exit": trips[1].exit}),),
            times,
            prices,
            WIDE,
            FEE,
            list(result.values),
        )
    with pytest.raises(FoundryError, match="backtest_coverage"):
        daily(frames[:1], trips, times, prices, WIDE, FEE, list(result.values))


def test_replay_refuses_a_rewritten_fit_or_rules_and_modified_csv(tmp_path):
    path, plan = inputs(tmp_path)
    service = StudyService(ROOT, tmp_path / "state", path)
    with closing(Journal(service.state)) as j:
        identity = train(ROOT, j, plan, tmp_path, datetime.now(UTC))
        saved = require_study(ROOT, j, plan)
    sha, rows = local_bars(tmp_path, plan, "AAA")
    altered = saved.model_copy(update={"instruments": saved.instruments[::-1]})
    with pytest.raises(FoundryError, match="backtest_divergence"):
        _compare(altered, "AAA", rows, sha)
    wrong = saved.rehearsal.model_copy(
        update={"results": saved.rehearsal.results[::-1]}
    )
    with pytest.raises(FoundryError, match="backtest_divergence"):
        _compare(saved.model_copy(update={"rehearsal": wrong}), "AAA", rows, sha)
    request = BacktestRequest(symbol="AAA", artifact=identity)
    with pytest.raises(FoundryError, match="backtest_identity"):
        run(
            ROOT,
            service.state,
            plan,
            tmp_path,
            request.model_copy(update={"symbol": "XYZ"}),
        )
    with pytest.raises(FoundryError, match="backtest_identity"):
        entry.invoke(
            {
                "operation": "backtest",
                "state": str(service.state),
                "config": str(path),
                "config_identity": "1" * 64,
                "request": request.wire(),
                "offline": True,
            }
        )
    with (tmp_path / "AAA.csv").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(FoundryError, match="study_digest"):
        run(ROOT, service.state, plan, tmp_path, request)


def test_cli_api_worker_share_exact_historical_projection(tmp_path, capsys):
    plan_path, plan = inputs(tmp_path)
    state = tmp_path / "state"
    base = [
        "--root",
        str(ROOT),
        "--state",
        str(state),
        "--minute-study",
        str(plan_path),
    ]
    command = [*base, "backtest", "--symbol", "AAA"]
    assert main(command) == 1
    assert "study_missing" in capsys.readouterr().err
    assert main([*base, "study"]) == 0
    artifact = json.loads(capsys.readouterr().out)["artifact"]
    assert main(command) == 0
    tape = json.loads(capsys.readouterr().out)
    assert tape["artifact"] == artifact and tape["sessions"] == 2
    assert len(tape["runs"]) == 5 and tape["target_pct"] == 5
    assert all(len(r["daily"]) == 2 and len(r["values"]) == 90 for r in tape["runs"])
    assert all(r["daily"][0]["opening_equity"] == 500 for r in tape["runs"])
    assert not tape["live_authorized"] and tape["environment"] == "historical-backtest"
    desk = StudyService(ROOT, state, plan_path)
    app = create_app(
        lambda: Manager(Store(tmp_path / "daily"), FakeRunner()),
        paper_factory=lambda: desk,
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as http:
        path = "/api/v1/backtests"
        body = {"symbol": "AAA", "artifact": artifact}

        def post(**extra):
            return http.post(path, headers=HEADERS, json={**body, **extra})

        good = post()
        assert good.status_code == 200 and good.json() == tape
        assert post(artifact="2" * 64).status_code == 409
        assert post(symbol="XYZ").status_code == 409
        for name in ("config", "account", "price", "url", "target_pct"):
            assert post(**{name: "unexpected"}).status_code == 422
        watch = http.post("/api/v1/portfolio", json={}, headers=HEADERS).json()
        assert watch["environment"] == "disconnected" and watch["total"] is None
        assert http.get(path).status_code == 405
