"""Paper adapter contract with a fixture broker. No authenticated requests."""

from datetime import timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

import signal_foundry.trading.engine as engine_module
from signal_foundry.boundary import FoundryError, encode
from signal_foundry.trading.alpaca import order
from signal_foundry.trading.entry import _paper
from signal_foundry.trading.market_time import MINUTE
from signal_foundry.trading.service import Action, PaperService
from signal_foundry.trading.study import require_study, train
from tests.minute_helpers import SESSIONS, bars
from tests.paper_helpers import NOW, ROOT, FixedTime, config
from tests.test_paper_core import setup as setup


def page():
    return {
        "bars": [
            {
                "t": b.at.isoformat(),
                "o": float(b.open),
                "h": float(b.high),
                "l": float(b.low),
                "c": float(b.close),
                "v": 10,
            }
            for b in bars()
        ],
        "next_page_token": None,
    }


@pytest.fixture
def history(setup):
    """Use the real calendar, pagination, persistence and worker dispatch code."""
    engine, journal, vendor = setup
    original = vendor.calendar
    vendor.calendar = [s.wire() for s in SESSIONS]
    vendor.page = page()
    chosen = config().wire()
    chosen["plan"]["selection_end"] = SESSIONS[4].opening.isoformat()
    engine.config = config(**chosen)
    journal.set("config", engine.config.wire(), kind="fixture")
    yield engine, journal, vendor, original


def test_broker_workbench_never_authorizes_or_dispatches_preview(history, tmp_path):
    engine, journal, vendor, original = history
    # Two dates in the test interval. The clock is several sessions later.
    before = engine.status()
    assert before.workbench.available == () and before.workbench.connection is None
    assert not vendor.calls
    checked = _paper(engine, Action(operation="probe"), tmp_path)
    assert checked.account_digest == engine.config.account_digest
    assert checked.status.workbench.connection.account_matches
    assert checked.status.workbench.connection.market_open
    with pytest.raises(FoundryError, match="study_missing"):
        engine.preview("AAA")
    with pytest.raises(FoundryError, match="paper_symbol"):
        engine.preview("XYZ")
    with pytest.raises(FoundryError, match="data_missing"):
        train(ROOT, journal, engine.config, tmp_path, NOW)
    engine.acquire("AAA")
    assert engine.status().workbench.available == ("AAA",)
    with pytest.raises(FoundryError, match="data_missing"):
        train(ROOT, journal, engine.config, tmp_path, NOW)
    for s in ("BBB", "CCC"):
        engine.acquire(s)
    calls = len(vendor.calls)
    result = _paper(engine, Action(operation="train"), tmp_path)
    assert result.status.workbench.study.training_days == 4
    assert len(vendor.calls) == calls
    assert result.artifact == train(ROOT, journal, engine.config, tmp_path, NOW)
    report = require_study(ROOT, journal, engine.config)
    assert report.decision == "NO_GO" and not report.broker_authorized
    vendor.page = None
    vendor.calendar = original
    result = _paper(engine, Action(operation="preview", symbol="AAA"), tmp_path)
    preview = result.status.workbench.preview
    assert preview.as_of == NOW and not preview.order_authorized
    assert preview.model_identity == report.instruments[0].model.identity
    assert not preview.on_schedule
    assert preview.above_hurdle == (preview.predicted_bps > preview.hurdle_bps)
    assert journal.order_keys() == [] and journal.get("research") is None
    assert not (journal.root / "qualification.json").exists()
    assert all(call[1] == "GET" for call in vendor.calls)
    assert journal.get("state") == "initialized"
    journal.verify()


@pytest.mark.parametrize("fault", ["plan", "raw_pages", "source"])
def test_history_rechecks_normalized_and_source_artifacts(history, tmp_path, fault):
    engine, journal, _, _ = history
    for s in engine.config.plan.symbols:
        engine.acquire(s)
    data = journal.read_artifact(journal.get("dataset/AAA"))
    if fault == "source":
        digest = data["raw_pages"][0]
        (journal.root / "artifacts" / (digest + ".json")).write_bytes(b"{}")
    else:
        if fault == "plan":
            data["plan_identity"] = "c" * 64
        else:
            data["raw_pages"] = []
        journal.set("dataset/AAA", journal.artifact(data), kind="corruption")
    with pytest.raises(FoundryError, match="study_identity|paper_integrity"):
        train(ROOT, journal, engine.config, tmp_path, NOW)
    assert journal.get("study") is None


def test_reject_unexpected_feed_identity_gap_and_time_rollover(setup, monkeypatch):
    engine, journal, vendor = setup
    vendor.page = {"symbol": "BBB", "bars": []}
    with pytest.raises(FoundryError, match="data_symbol"):
        engine._observe("AAA")
    vendor.page = None
    request = vendor.request

    def wrong_symbol(host, method, path, **kwargs):
        response = request(host, method, path, **kwargs)
        if path.endswith("quotes/latest"):
            response["symbol"] = "BBB"
        return response

    monkeypatch.setattr(vendor, "request", wrong_symbol)
    with pytest.raises(FoundryError, match="data_symbol"):
        engine._observe("AAA")
    monkeypatch.setattr(vendor, "request", request)
    vendor.page = request(
        "data",
        "GET",
        "/bars",
        query={"start": (NOW - 3 * MINUTE).isoformat(), "end": NOW.isoformat()},
    )
    vendor.page["bars"][1]["v"] = 0
    with pytest.raises(FoundryError, match="feature_gap"):
        engine._observe("AAA")
    vendor.page["bars"][1]["t"] = (NOW - timedelta(seconds=90)).isoformat()
    with pytest.raises(FoundryError, match="data_order"):
        engine._observe("AAA")
    vendor.page = None
    with pytest.raises(FoundryError, match="paper_symbol"):
        engine._observe("OTHER")
    tick = iter([NOW + timedelta(seconds=59), NOW + MINUTE])

    class Rollover(FixedTime):
        @classmethod
        def now(cls, tz=None):
            return next(tick)

    original_clock = engine.broker.clock().model_copy(
        update={"at": NOW + timedelta(seconds=59)}
    )
    monkeypatch.setattr(engine.broker, "clock", lambda: original_clock)
    vendor.quote_at = (NOW + timedelta(seconds=59)).isoformat()
    monkeypatch.setattr(engine_module, "datetime", Rollover)
    with pytest.raises(FoundryError, match="feature_freshness"):
        engine._observe("AAA")
    assert journal.order_keys() == []


def test_probe_and_status_are_bounded_by_configuration(setup, monkeypatch, tmp_path):
    engine, journal, vendor = setup
    clock = engine.broker.clock().model_copy(update={"at": NOW - MINUTE})
    monkeypatch.setattr(engine.broker, "clock", lambda: clock)
    with pytest.raises(FoundryError, match="market_clock"):
        engine.probe()
    assert engine.status().workbench.connection is None
    journal.set("code", "f" * 64, kind="changed")
    result = engine.status()
    assert result.state == "identity_mismatch" and result.workbench is None
    assert not result.enabled and not result.positions
    journal.set("study", "a" * 64, kind="missing_artifact")
    path = tmp_path / "paper.json"
    path.write_bytes(encode(engine.config.wire()))
    service = PaperService(ROOT, journal.root, path)
    assert service.action(Action(operation="stop")).status.stopped
    assert journal.get("stopped")
    assert not vendor.orders


@pytest.mark.parametrize("issue", ["id", "missing", "extra", "intent"])
def test_working_order_snapshots_must_agree(setup, monkeypatch, issue):
    engine, journal, vendor = setup
    vendor.status = "accepted"
    engine.start()
    engine.cycle("AAA")
    active = engine.broker.open_orders()
    if issue == "id":
        next(iter(vendor.orders.values()))["id"] = "2" * 36
    elif issue == "missing":
        monkeypatch.setattr(engine.broker, "open_orders", lambda: ())
    elif issue == "extra":
        monkeypatch.setattr(engine.broker, "open_orders", lambda: active + active)
    else:
        next(iter(vendor.orders.values()))["symbol"] = "BBB"
    with pytest.raises(FoundryError, match="order_divergence"):
        engine.reconcile()
    assert journal.get("state") == "reconciliation_required"
    if issue in {"id", "intent"}:
        with pytest.raises(FoundryError, match="order_divergence"):
            engine.cancel()
        assert journal.get("stopped") and all(
            call[1] != "DELETE" for call in vendor.calls
        )


def test_reject_fills_outside_limit_and_orders_from_other_profiles(setup):
    engine, _, vendor = setup
    engine.start()
    engine.cycle("AAA")
    value = next(iter(vendor.orders.values()))
    for side, price in (("buy", "200"), ("sell", "10")):
        with pytest.raises(ValidationError, match="Execution violates"):
            order({**value, "side": side, "filled_avg_price": price})
    for bad in ({"extended_hours": True}, {"legs": [{}]}):
        with pytest.raises(FoundryError, match="unsupported_order"):
            order({**value, **bad})


@pytest.mark.parametrize("during_write", [False, True])
def test_verified_dossier_must_remain_valid_until_dispatch(
    setup, monkeypatch, during_write
):
    engine, journal, vendor = setup
    engine.start()
    deadline = NOW + timedelta(seconds=1)
    monkeypatch.setattr(
        engine, "qualification", lambda: {"valid_until": deadline.isoformat()}
    )
    observed = [NOW]

    class Clock:
        @staticmethod
        def now(tz):
            return observed[0]

    monkeypatch.setattr(engine_module, "datetime", Clock)
    original = journal.set

    def delay(key, value, *, kind):
        original(key, value, kind=kind)
        if kind == ("intent" if during_write else "decision"):
            observed[0] = deadline

    monkeypatch.setattr(journal, "set", delay)
    with pytest.raises(FoundryError, match="admission_expired"):
        engine.cycle("AAA")
    assert len(journal.order_keys()) == int(during_write)
    assert all(method != "POST" for _, method, *_ in vendor.calls)


def test_previous_session_gain_cannot_mask_daily_loss(setup):
    engine, journal, _ = setup
    engine.start()
    account = engine.account()
    yesterday = account.model_copy(
        update={"observed_at": NOW - timedelta(days=1), "equity": Decimal("10025")}
    )
    journal.set("account", yesterday.wire(), kind="prior_session")
    assert engine._loss_reference(account, account) == Decimal("10025")
    assert engine._loss_reference(account, account) == Decimal("10025")
    with pytest.raises(FoundryError, match="loss_limit"):
        engine.reconcile()
    assert journal.get("stopped")
    journal.set("account", account.wire(), kind="current_session")
    with pytest.raises(FoundryError, match="admission_expired"):
        engine._loss_reference(account, yesterday)
