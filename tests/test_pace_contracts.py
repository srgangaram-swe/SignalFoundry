"""Cross-book checks use an independently priced synthetic session."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from pydantic import ValidationError

from foundry_build import pace_reference as reports
from foundry_build.policy_fixture import make_fixture
from signal_foundry.boundary import FoundryError
from signal_foundry.trading.pace import engine
from signal_foundry.trading.pace.contracts import PaceHistory, PacePanel
from signal_foundry.trading.policy_lab.contracts import Toolchain
from signal_foundry.trading.policy_lab.plan import Work, read_plan
from tests.paper_helpers import ROOT


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    path = make_fixture(tmp_path_factory.mktemp("plain") / "study", pace=True)
    plan = read_plan(path)
    bars = np.full((22, len(plan.symbols), 390, 5), 90.0)
    worker = Toolchain(
        package="d" * 64, python="3.12.1", numpy="2.1.0", sklearn="1.4.2", xgboost=None
    )
    # After 20 constant sessions, every predicted return and every hold
    # return is zero. Forced trades still pay $0.18 each. Five can settle.
    panel = engine.evaluate("a" * 64, plan, bars, worker)
    return path, plan, bars, worker, panel


def test_closed_form_engine_and_no_label_leak(flat, monkeypatch):
    path, plan, bars, worker, panel = flat
    assert panel.days == plan.days[-2:] and all(x == 0 for x in panel.envelope)
    saved = PaceHistory(blocks=(panel,))
    summary = reports.summarize(saved)
    assert summary["scores"][0]["test"] == 0
    assert panel.version == "pace-2" and not any(panel.scheduled_envelope)
    assert summary["observed"]["scheduled"]["maximum"] == 0
    assert summary["scores"][0]["rank"] is None
    assert summary["books"][13]["net"] == -1.8
    assert summary["books"][13]["blocked"] == 6
    assert summary["books"][28]["net"] == -2.88
    assert summary["books"][28]["blocked"] == 0
    assert summary["books"][28]["fees"] == pytest.approx(2.88)
    assert all(r["maximum"] == 0 for r in summary["observed"]["limits"])
    with pytest.raises(ValueError, match="20 prior"):
        engine.evaluate("a" * 64, plan, bars[1:], worker)
    job = Work(location=str(path), plan_digest=plan.identity)
    monkeypatch.setattr(engine, "_toolchain", lambda *args: worker)
    monkeypatch.setattr(engine, "inputs", lambda *args: (bars, ()))
    assert engine.compare(ROOT, job).sessions == panel.sessions
    monkeypatch.setattr(engine, "inputs", lambda *args: (bars[1:], ()))
    with pytest.raises(FoundryError, match="pace_input"):
        engine.compare(ROOT, job)
    changed = bars.copy()
    changed[-1, 0, 71, 0] = 91
    after = engine.evaluate("a" * 64, plan, changed, worker)
    assert after.sessions[0] == panel.sessions[0]
    assert after.sessions[1].scores[0].test > 0

    def first(r):
        return r.books[13].sessions[-1].orders[0]

    assert first(after).signal == first(panel).signal
    assert first(after).net == 0.819 and first(panel).net == -0.18
    assert after.sessions[1].scheduled[-1] == 0.819
    assert after.sessions[1].frictionless == 1
    assert after.scheduled_envelope[-1] == 0.819
    observed = reports.summarize(PaceHistory(blocks=(after,)))["observed"]["scheduled"]
    assert observed["block_budget_mean"] == 0.4095
    assert observed["frictionless"] == 1
    # Even when all accounts are losing overall, the hindsight schedule can
    # keep just their profitable trades. An internally consistent lower total
    # is therefore impossible. The same holds at zero cost.
    forged = after.wire()
    forged["sessions"][1].update(scheduled=[0] * 46)
    forged["scheduled_envelope"] = [0] * 46
    with pytest.raises(ValidationError, match="observed opportunity"):
        PacePanel.model_validate(forged)
    forged = after.wire()
    forged["sessions"][1].update(frictionless=0.9)
    with pytest.raises(ValidationError, match="gross opportunity"):
        PacePanel.model_validate(forged)


def test_interruptions_are_missing_even_in_the_reference_summary(flat):
    _, plan, bars, worker, _ = flat
    gap = bars.copy()
    gap[-1, 0, 71] = np.nan
    panel = engine.evaluate("a" * 64, plan, gap, worker)
    totals = reports.summarize(PaceHistory(blocks=(panel,)))
    assert "net" not in totals["books"][13]
    assert totals["common"] == {"blocks": 0, "books": []}
    assert totals["observed"]["full_days"] == 1
    assert (
        reports._contrast(totals["books"], "settled.fast", "settled.rank_time")[
            "contrast"
        ]
        is None
    )
    altered = panel.books[0].model_copy(
        update={
            "sessions": (panel.books[0].sessions[0].model_copy(update={"net": 0.5}),)
        }
    )
    with pytest.raises(ValueError, match="do not add up"):
        reports.totals([altered])


def test_reject_mixed_or_falsified_accounts(flat):
    sample = flat[-1].wire()

    def reject(change):
        x = deepcopy(sample)
        change(x)
        with pytest.raises(ValidationError):
            PacePanel.model_validate(x)

    with pytest.raises(ValidationError):
        PaceHistory.model_validate({"blocks": [sample, sample]})
    for update in [
        {"order_authorized": 0},
        {"order_authorized": True},
        {"days": sample["days"][:1]},
        {"backend": "xgboost"},
        {"symbols": ["AAA"] * 5},
        {"envelope": [0] + [10] * 45},
        {"version": "pace-1"},
        {"scheduled_envelope": [0] + [10] * 45},
        {"books": sample["books"][::-1]},
    ]:
        with pytest.raises(ValidationError):
            PacePanel.model_validate(sample | update)

    def one_day(x, n):
        for s in first(x)["scores"]:
            s.update(examples=n)

    def first(x):
        return x["sessions"][0]

    reject(lambda x: first(x).update(missing=3900))
    for tag in ("version", "environment", "order_authorized"):
        reject(lambda x, tag=tag: x.pop(tag))
    reject(lambda x: first(x).pop("scheduled"))
    reject(lambda x: first(x).update(scheduled=[0] + [1] * 45, frictionless=1.1))
    reject(lambda x: first(x).update(frictionless=9))
    reject(lambda x: first(x).update(frictionless=1e-10))
    reject(lambda x: first(x).update(scheduled=[0] * 44 + [1, 1]))
    reject(lambda x: first(x).update(missing=390 * len(sample["symbols"])))
    reject(lambda x: one_day(x, 1))
    reject(
        lambda x: x["books"][28]["sessions"][1]["orders"][0]["signal"].update(
            prediction=0.1
        )
    )
    reject(lambda x: first(x)["scores"].reverse())
    reject(lambda x: first(x)["scores"][2].update(zero=1))
    reject(lambda x: first(x)["scores"][0].update(observations=3))
    reject(lambda x: first(x)["scores"][1].update(ranked=1))
    reject(lambda x: first(x)["scores"][1].update(rank=2, ranked=4))
    reject(lambda x: first(x["books"][0]).update(net=1))
    reject(lambda x: x["books"][0]["sessions"].pop())

    def disk(x, j):
        return first(x["books"][j])["orders"][0]

    reject(lambda x: disk(x, 13)["signal"].update(prediction=0.1))
    reject(lambda x: disk(x, 28)["signal"].update(symbol="ZZZ"))
    reject(lambda x: disk(x, 28).update(low=89))
    reject(lambda x: first(x["books"][13]).update(rejected=0))
    for field in ("close", "symbol", "buy", "low", "net", "gap", "windfall", "slots"):

        def conflict(x, f=field):
            for j in (14, 29):
                t = disk(x, j)
                d = first(x["books"][j])
                if f == "close":
                    t["signal"].update(close=89)
                if f == "symbol":
                    t["signal"].update(symbol="ZZZ")
                if f == "low":
                    t.update(low=89)
                if f == "net":
                    t.update(net=-1.0)
                if f == "buy":
                    t.update(buy=91, net=-1.181)
                    d.update(net=-1.901 if j == 14 else -2.441)
                if f == "windfall":
                    t.update(sell=95, net=4.815)
                    d.update(net=4.095 if j == 14 else 3.555)
                if f == "gap":
                    t.update(buy=None, sell=None, low=None, net=None, status="gap")
                    d.update(net=None, orders=[t], rejected=0)
                    x["books"][j]["sessions"][1].update(net=None, orders=[], rejected=0)
                if f == "slots":
                    x["books"][j]["sessions"].pop()

        reject(conflict)
