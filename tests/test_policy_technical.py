"""Independent weighted sums, leakage probes and adversarial validator checks."""

from __future__ import annotations

import math
from copy import deepcopy
from statistics import fmean

import numpy as np
import pytest
from pydantic import ValidationError

from foundry_build.policy_fixture import make_fixture
from signal_foundry.trading.policy_lab.boost import bagged
from signal_foundry.trading.policy_lab.contracts import PolicyReport
from signal_foundry.trading.policy_lab.indicators import (
    features,
    indicators,
    relative_volume,
    smooth,
)
from signal_foundry.trading.policy_lab.panel import inputs
from signal_foundry.trading.policy_lab.plan import HURDLE, Plan, read_plan
from signal_foundry.trading.policy_lab.service import PolicyLab
from signal_foundry.trading.policy_lab.technical import (
    evaluate_technical,
    forecast,
)
from signal_foundry.trading.policy_lab.technical_contract import (
    Reading,
    audit_technical,
    selections,
)
from tests.paper_helpers import ROOT
from tests.test_research_integration import runner as runner


def ending(series, n, alpha):
    """Independent finite weighted sum, including the initial sample mean."""
    base = (1 - alpha) ** (len(series) - n) * fmean(series[:n])
    rest = math.fsum(v * (1 - alpha) ** i for i, v in enumerate(reversed(series[n:])))
    return base + alpha * rest


def scalar(hour):
    o, h, low, c, v = hour.T
    gains = np.diff(c)
    a = ending(np.maximum(0, gains), 14, 1 / 14)
    b = ending(np.maximum(0, -gains), 14, 1 / 14)
    lines = [
        ending(c[:end], 12, 2 / 13) - ending(c[:end], 26, 2 / 27)
        for end in range(26, 61)
    ]
    tr = [
        max(h[t] - low[t], abs(h[t] - c[t - 1]), abs(low[t] - c[t - 1]))
        for t in range(1, 60)
    ]
    last = c[-1]
    typical = np.average((h + low + c) / 3, weights=v)
    return [
        100 * a / (a + b) if a + b else 50,
        10000 * lines[-1] / last,
        (lines[-1] - ending(lines, 9, 0.2)) * 10000 / last,
        (last / typical - 1) * 10000,
        10000 * ending(tr, 14, 1 / 14) / last,
        10000 * (last / o[0] - 1),
        sum(v[-10:]) / sum(v),
    ]


def test_against_scalar_definition_and_no_peeking(tmp_path, monkeypatch):
    path = make_fixture(tmp_path / "bars", technical=True)
    plan = read_plan(path)
    bars, _ = inputs(path.parent, plan)
    hour = bars[0, :, :60]
    np.testing.assert_allclose(
        indicators(hour), [scalar(a) for a in hour], rtol=1e-10, atol=2e-10
    )
    distorted = hour.copy()
    distorted[:, :, :4] *= 3
    distorted[:, :, 4] *= 7
    np.testing.assert_allclose(indicators(hour), indicators(distorted), atol=2e-10)
    distorted[0, 1] = np.nan
    x = features(distorted)
    assert np.isnan(x[0]).all()
    np.testing.assert_allclose(x[1:], features(distorted[1:]))
    with pytest.raises(ValueError):
        indicators(distorted)
    with pytest.raises(ValueError):
        smooth(hour[:, :5, 3], 14, 1 / 14)
    # Current labels, subsequent sessions and bars in the wait minute are unknown.
    # The root environment has no ML backend. Spy on the draw here and run
    # the real model through the isolated worker in the integration test.
    calls = []

    def record(backend, x, y, test, *, clean, forest, seed):
        assert clean and not forest
        calls.append((seed, x.copy(), y.copy()))
        return np.full(len(test), y.mean())

    monkeypatch.setattr("signal_foundry.trading.policy_lab.boost._predict", record)
    before = evaluate_technical(plan, bars)
    changed = bars.copy()
    changed[20, :, 60:, :4] *= 0.8
    changed[21, :, :, :4] *= 0.7
    after = evaluate_technical(plan, changed)
    assert len(calls) == 32
    for i in range(4):
        assert calls[i][0] == calls[i + 4][0]
        np.testing.assert_array_equal(calls[i][1], calls[i + 4][1][:, :-7])
        np.testing.assert_array_equal(calls[i][2], calls[i + 4][2])
    for i in range(8):
        np.testing.assert_array_equal(calls[i][1], calls[i + 16][1])
        np.testing.assert_array_equal(calls[i][2], calls[i + 16][2])
    assert before[0].signals == after[0].signals
    assert before[0].train == after[0].train
    assert before[0].orders != after[0].orders
    assert evaluate_technical(plan, bars) == before


def test_flat_unidirectional_and_insufficient_history():
    hour = np.full((3, 60, 5), 12.37)
    hour[1, :, :4] += np.arange(60)[:, None]
    hour[2, :, :4] -= np.arange(60)[:, None] / 10
    x = indicators(hour)
    np.testing.assert_array_equal(x[:, 0], [50, 100, 0])
    assert not x[0, 1:6].any()
    prior = np.tile(hour, (14, 1, 1, 1))
    prior[:4, 0, 1] = np.nan
    prior[:5, 2, 0] = np.nan
    np.testing.assert_allclose(
        relative_volume(prior, hour), [1, 1, np.nan], equal_nan=True
    )
    with pytest.raises(ValueError):
        relative_volume(prior[:4], hour)


def test_ties_votes_and_same_pick_veto():
    def reading(symbol, **kwargs):
        raw = dict(
            symbol=symbol,
            close=40.0,
            rsi=70.0,
            macd=3.0,
            histogram=1.0,
            gap=0.0,
            atr=2.0,
            move=0.0,
            share=0.1,
            relative=1.0,
            price=50.0,
            augmented=40.0,
        )
        return Reading(**(raw | kwargs))

    first = reading("AAA", relative=None, augmented=0.0)
    second = reading("BBB", rsi=50.0, gap=0.1)
    third = reading("CCC", rsi=71.0, histogram=-1.0, gap=1.0)
    assert first.votes == (True, True, False) and not first.passes
    assert second.votes == (False, True, True) and second.passes
    assert third.votes == (False, False, True)
    chosen = selections((first, second, third))
    assert chosen["hour_hold"] == chosen["price"] == first
    assert chosen["veto"] is None
    assert chosen["combined"] == chosen["vote"] == second
    assert selections((second,))["veto"] == second
    assert not any(selections(()).values())
    assert selections((reading("DDD", price=HURDLE),))["price"] is None
    assert selections((reading("DDD", price=60.0, close=1.0), first))["price"] == first
    with pytest.raises(ValidationError):
        reading("DDD", rsi=101.0)
    with pytest.raises(ValidationError):
        reading("DDD", macd=math.inf)


def test_no_eligible_name_and_no_endpoint(tmp_path):
    with pytest.raises(ValueError, match="one single"):
        make_fixture(tmp_path / "both", technical=True, opening=True)
    file = make_fixture(tmp_path / "gap", technical=True, test_days=1)
    plan = read_plan(file)
    data, _ = inputs(file.parent, plan)
    with pytest.raises(ValidationError):
        Plan.model_validate(plan.wire() | {"days": plan.days[1:]})
    with pytest.raises(ValueError, match="dimensions"):
        evaluate_technical(plan, data[1:])
    with pytest.raises(ValueError, match="first hour"):
        forecast(plan, plan.days[-1], data[:20], data[-1, :, :61])
    with pytest.raises(ValueError, match="Missing"):
        forecast(plan, plan.days[-1], data[:20] * np.nan, data[-1, :, :60])
    # Constant historical labels exercise the degenerate model path without
    # using the backend outside its dedicated environment.
    data[:20, :, 380, 0] = data[:20, :, 61, 0]
    data[-1, :, 61] = np.nan
    result = evaluate_technical(plan, data)
    assert all(v is None for v in result[0].realized)
    assert result[0].test is None and result[0].orders[0].outcome == "gap"
    audit_technical(result, plan.symbols)
    data[-1, :, :60, :4] *= 20
    empty = evaluate_technical(plan, data)
    assert not empty[0].signals and all(o.outcome == "idle" for o in empty[0].orders)
    audit_technical(empty, plan.symbols)
    x = np.ones((35, 2))
    with pytest.raises(ValueError, match="labels"):
        bagged("histogram", {"base": x}, x[:24, 0], np.arange(24), 1)
    with pytest.raises(ValueError, match="features"):
        bagged("histogram", {"base": x * np.nan}, x[:34, 0], np.arange(34), 1)


@pytest.mark.usefixtures("runner")
def test_worker_labels_tickets_and_rejected_tampering(tmp_path):
    from foundry_build import technical_reference as reference
    from foundry_build.policy_history import pack
    from signal_foundry.boundary import decode, encode
    from signal_foundry.trading.policy_lab.history import load_history

    file = make_fixture(tmp_path / "tech", technical=True, news=False)
    desk = PolicyLab(ROOT, tmp_path / "state", file)
    r = desk.compare()
    assert r.technical and r.opening is None and len(r.technical) == len(r.days)
    sample = tmp_path / "checked.json"
    sample.write_bytes(encode(r.wire()))
    bundle = pack(tmp_path / "archive", [("example", [sample])])
    old = load_history(ROOT, bundle, read_plan(file))
    assert old.windows[0].blocks[0] == r
    out = tmp_path / "audit.json"
    reference.main([str(out), str(sample)])
    result = decode(out.read_bytes())
    assert result["coverage"]["blocks"] == 1
    assert result["test"]["rows"] == 10 and result["train"]["rows"] == 200
    assert sum(result["agreement"]["support"]) == 10
    assert len(result["methods"]) == 10 and len(result["comparisons"]) == 4
    with pytest.raises(FileExistsError):
        reference.main([str(out), str(sample)])
    with pytest.raises(SystemExit):
        reference.main([str(out)] + [str(sample)] * 25)
    with pytest.raises(ValueError, match="indicator"):
        reference.summary([])
    with pytest.raises(ValueError):
        reference.summary([r, r])

    day = r.technical[0]
    assert day.test
    cash = day.orders[0]
    assert cash.trade and cash.trade.entry == 61 and cash.trade.exit == 380
    bad_fills = [
        cash.wire() | {"trade": cash.trade.wire() | {"entry": 6}},
        cash.wire() | {"net": cash.net + 1},
        {"method": "hour_hold", "trade": None, "net": 0, "outcome": "idle"},
        {"method": "hour_hold", "trade": None, "net": None, "outcome": "gap"},
    ]
    bad_days = [
        {"train": day.train.wire() | {"rows": 31}},
        {"test": None},
        {"test": day.test.wire() | {"rows": 1}},
        {"test": day.test.wire() | {"blend": day.test.blend + 1}},
        {"realized": [None] * len(day.realized)},
        {"realized": day.realized[:-1]},
        {"signals": day.signals[::-1]},
        {"orders": day.orders[::-1]},
        *[{"orders": [x, *day.orders[1:]]} for x in bad_fills],
    ]
    for changes in bad_days:
        payload = deepcopy(r.wire())
        payload["technical"][0].update(changes)
        with pytest.raises(ValidationError):
            PolicyReport.model_validate(payload)
    for key in ("close", "rsi", "price"):
        payload = deepcopy(r.wire())
        payload["technical"][0]["signals"][0][key] = float("nan")
        with pytest.raises(ValidationError):
            PolicyReport.model_validate(payload)
    with pytest.raises(ValidationError):
        PolicyReport.model_validate(r.wire() | {"technical": [day]})
    altered = deepcopy(r.wire())
    # Same pick, distinct low during the same trade.
    matching = False
    for record in altered["technical"]:
        seen = set()
        for item in record["orders"]:
            trade = item["trade"]
            if trade and trade["symbol"] in seen:
                trade["low"] -= 0.01
                matching = True
                break
            if trade:
                seen.add(trade["symbol"])
    assert matching
    with pytest.raises(ValidationError, match="Conflicting paths"):
        PolicyReport.model_validate(altered)
