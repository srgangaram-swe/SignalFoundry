"""Exercise private binding, read-only checks and shared paper sizing end to end."""

import hashlib
import json
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import signal_foundry.trading.alpaca as broker_module
import signal_foundry.trading.binding as binding
import signal_foundry.trading.engine as engine_module
import signal_foundry.trading.service as service_module
from signal_foundry.boundary import FoundryError, encode
from signal_foundry.cli import main
from signal_foundry.trading.alpaca import HTTPS, Alpaca, Credentials
from signal_foundry.trading.engine import Engine
from signal_foundry.trading.entry import Request, _operate, _paper
from signal_foundry.trading.models import Limits, Order, PaperConfig
from signal_foundry.trading.service import Action, PaperService
from signal_foundry.trading.sizing import check_size, quote_size
from signal_foundry.trading.store import Journal
from tests.paper_helpers import NOW, ROOT, FixedTime, Vendor, config
from tests.test_paper_core import setup as setup
from tests.test_paper_transport import wire as wire


@pytest.fixture
def unbound(tmp_path, monkeypatch):
    cfg = config(enabled=False, account_digest="0" * 64)
    path = tmp_path / "unbound.json"
    path.write_bytes(encode(cfg.wire()))
    service = PaperService(ROOT, tmp_path / "check", path)
    vendor = Vendor()
    original = vendor.request

    def fixture(host, method, url, **kwargs):
        result = original(host, method, url, **kwargs)
        if url == "/v2/account":
            result["account_number"] = "PAPER_FIXTURE_ONLY"
        return result

    def execute(command, *, payload, **kwargs):
        assert b"PAPER_FIXTURE_ONLY" not in payload
        req = Request.model_validate_json(payload)
        j = Journal(service.state)
        try:
            with j.exclusive():
                result = _operate(j, req)
                return encode({"result": result.wire()})
        finally:
            j.close()

    monkeypatch.setattr(vendor, "request", fixture)
    monkeypatch.setattr(Engine, "broker", property(lambda _: Alpaca(vendor)))
    monkeypatch.setattr(service_module, "execute", execute)
    monkeypatch.setattr(engine_module, "datetime", FixedTime)
    monkeypatch.setattr(broker_module, "datetime", FixedTime)
    monkeypatch.setattr(
        binding, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True))
    )
    monkeypatch.setattr(binding.getpass, "getpass", lambda _: "PAPER_FIXTURE_ONLY")
    service.action(Action(operation="initialize"))
    return service, vendor, tmp_path / "bound.json"


def test_private_binding_is_fresh_read_only_and_cannot_change_authority(
    unbound, capsys
):
    service, vendor, path = unbound
    args = [
        "--root",
        str(ROOT),
        "--paper-config",
        str(service.config_path),
        "--paper-state",
        str(service.state),
        "paper",
        "bind",
        "--file",
        str(path),
    ]
    assert main(args) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {
        "bound": True,
        "enabled": False,
        "next": "initialize_new_paper_state",
    }
    chosen = PaperConfig.model_validate_json(path.read_bytes())
    assert chosen.account_digest == config().account_digest
    assert chosen == service.config.model_copy(
        update={"account_digest": config().account_digest}
    )
    assert path.stat().st_mode & 0o777 == 0o600
    assert service.config.account_digest == "0" * 64
    assert all(c[1] == "GET" for c in vendor.calls) and len(vendor.calls) == 4
    assert main(args) == 1
    assert len(vendor.calls) == 4
    for data in (
        path.read_bytes(),
        (service.state / "paper.sqlite").read_bytes(),
        output.out.encode(),
        output.err.encode(),
    ):
        assert b"PAPER_FIXTURE_ONLY" not in data
        assert b"fixture-account" not in data
        assert hashlib.sha256(b"PAPER_FIXTURE_ONLY").hexdigest().encode() not in data
    with pytest.raises(ValidationError):
        Action.model_validate({"operation": "bind", "expected_number": "1" * 64})


@pytest.mark.parametrize(
    "fault",
    [
        "wrong",
        "occupied",
        "unconfirmed",
        "unknown",
        "non_tty",
        "echo",
        "unsafe",
        "link",
        "stopped",
        "changed",
        "environment",
        "race",
    ],
)
def test_binding_checks_fail_closed_and_keep_original(unbound, monkeypatch, fault):
    service, vendor, path = unbound
    original = service.config_path.read_bytes()
    if fault == "wrong":
        monkeypatch.setattr(binding.getpass, "getpass", lambda _: "SOME_OTHER_ACCOUNT")
    elif fault == "occupied":
        vendor.positions["AAA"] = Decimal("1")
    elif fault == "unconfirmed":
        monkeypatch.setattr(binding.getpass, "getpass", lambda _: " ")
    elif fault == "unknown":
        monkeypatch.setattr(
            service, "check_account", lambda _: SimpleNamespace(account_digest=None)
        )
    elif fault == "non_tty":
        monkeypatch.setattr(binding.sys.stdin, "isatty", lambda: False)
    elif fault == "echo":

        def no_tty(_):
            raise binding.getpass.GetPassWarning()

        monkeypatch.setattr(binding.getpass, "getpass", no_tty)
    elif fault == "unsafe":
        path.parent.chmod(0o755)
    elif fault == "link":
        path.symlink_to(service.config_path)
    elif fault == "stopped":
        service.action(Action(operation="stop"))
    elif fault == "changed":
        service.config = config(enabled=True)
    elif fault == "environment":
        monkeypatch.setenv("APCA_API_KEY_ID", "fixture")
    else:

        def conflict(a, b):
            raise FileExistsError

        monkeypatch.setattr(binding.os, "link", conflict)
    with pytest.raises(
        FoundryError,
        match="paper_binding|account_identity|paper_baseline|credential_policy",
    ):
        binding.bind_disabled(service, path)
    assert not path.exists() or path.is_symlink()
    assert service.config_path.read_bytes() == original
    assert not list(path.parent.glob(".paper-pending-*"))
    assert all(c[1] == "GET" for c in vendor.calls)


def test_default_transport_rejects_any_write_and_scopes_are_disjoint(wire):
    registered, connection, hosts = wire
    for write in (None, "POST", "DELETE"):
        client = HTTPS(
            registered.journal, Credentials("testkey", "testsecret"), write=write
        )
        for method in ("DELETE", "POST", "PATCH"):
            if method != write:
                with pytest.raises(FoundryError, match="transport_policy"):
                    client.request("paper", method, "/v2/orders")
    assert not hosts and not connection.calls


@pytest.mark.parametrize(
    "case",
    [
        "allow",
        "hold",
        "sell",
        "size",
        "limit",
        "tick",
        "unbound",
        "unauthorized",
        "stale",
        "overlap",
        "bad_symbol",
        "closed",
    ],
)
def test_check_never_places_orders_or_binds_a_baseline(
    setup, tmp_path, case, monkeypatch
):
    engine, journal, vendor = setup
    options = {"enabled": False}
    expected = None
    symbol = "AAA"
    if case == "hold":
        options["candidate"] = "mean_reversion"
    if case == "sell":
        options["candidate"] = "mean_reversion"
        vendor.positions["AAA"] = Decimal("0.5")
    if case == "size":
        options["maximum_order_notional"] = "20"
    if case == "limit":
        options["max_orders"] = 1
    if case == "tick":
        vendor.quote_ask = vendor.quote_bid = 0.001
    if case == "unbound":
        options["account_digest"] = "0" * 64
        expected = "account_identity"
    if case == "unauthorized":
        expected = "admission_expired"
        previous = engine.account
        monkeypatch.setattr(
            engine,
            "account",
            lambda: previous().model_copy(
                update={"observed_at": NOW - timedelta(seconds=16)}
            ),
        )
    if case == "stale":
        vendor.quote_at = (NOW - timedelta(seconds=12)).isoformat()
        expected = "stale_quote"
    if case == "overlap":
        options["plan"] = {**config().plan.wire(), "end": NOW.isoformat()}
        expected = "preview_overlap"
    if case == "bad_symbol":
        symbol = "NOPE"
        expected = "paper_symbol"
    if case == "closed":
        vendor.clock_open = False
        expected = "market_session"
    engine.config = config(**options)
    journal.set("config", engine.config.wire(), kind="fixture")
    if expected:
        with pytest.raises(FoundryError, match=expected):
            engine.preflight(symbol)
        assert engine.status().desk.check is None
    else:
        result = _paper(engine, Action(operation="preflight", symbol=symbol), tmp_path)
        record = result.status.desk.check
        assert (
            result.status.last_action == "preflight"
            and record.order_authorized is False
        )
        assert record.expires == NOW + timedelta(seconds=10)
        assert record.action == {"hold": "hold", "sell": "sell"}.get(case, "buy")
        assert record.size_block == {
            "size": "notional_limit",
            "limit": "order_limit",
            "tick": "price_tick",
        }.get(case)
        if case == "sell":
            assert record.estimated_value == 50.5
        assert engine.status().desk.check == record
        vendor.quote_at = (NOW - timedelta(seconds=50)).isoformat()
        with pytest.raises(FoundryError, match="stale_quote"):
            engine.preflight(symbol)
        assert engine.status().desk.check is None
    assert journal.get("baseline") is None and not journal.order_keys()
    assert not vendor.orders and all(c[1] == "GET" for c in vendor.calls)
    assert journal.get("decision/AAA") is None
    journal.verify()


def test_order_projection_survives_restarts_and_never_exposes_ids(setup):
    engine, journal, vendor = setup
    engine.start()
    vendor.submit_failure = True
    with pytest.raises(FoundryError, match="provider_uncertain"):
        engine.cycle("AAA")
    view = engine.status().desk.recent[0]
    assert view.state == "unknown" and view.filled is None
    reboot = Engine(ROOT, journal, engine.config, Alpaca(vendor))
    reboot.reconcile()
    view = reboot.status().desk.recent[0]
    assert (
        view.state == "filled"
        and view.filled == 1
        and view.limit_price == Decimal("101.01")
    )
    assert set(view.wire()) == {
        "symbol",
        "side",
        "state",
        "quantity",
        "filled",
        "limit_price",
        "average_price",
    }
    assert len(vendor.orders) == 1
    key = journal.order_keys()[0]
    row = journal.get(key)
    row["intent"]["symbol"] = "OTHER"
    journal.set(key, row, kind="fixture_break")
    with pytest.raises(FoundryError, match="order_divergence"):
        reboot.status()


def test_last_exit_slot_is_reserved_even_for_partially_filled_positions(setup):
    engine, journal, vendor = setup
    engine.config = config(max_orders=2)
    journal.set("config", engine.config.wire(), kind="fixture")
    engine.start()
    vendor.status = "new"
    engine.cycle("AAA")
    order = next(iter(vendor.orders.values()))
    order.update(status="canceled", filled_qty="0.5", filled_avg_price="101.01")
    vendor.positions["AAA"] = Decimal("0.5")
    vendor.cash -= Decimal("50.505")
    recovered = Engine(ROOT, journal, engine.config, Alpaca(vendor))
    account = recovered.reconcile()
    quote = engine.broker.quote("AAA", "iex")
    for s in ("AAA", "BBB"):
        with pytest.raises(FoundryError, match="order_limit"):
            quote_size(engine.config, s, 1, account, quote, 1)
    sale = quote_size(engine.config, "AAA", 0, account, quote, 1)
    assert sale.side == "sell" and sale.quantity == Decimal("0.5")
    assert len(vendor.orders) == 1 and len(journal.order_keys()) == 1
    assert (
        Order.model_validate(journal.get(journal.order_keys()[0])["order"]).state
        == "canceled"
    )


def test_rounding_and_short_sale_checks():
    with pytest.raises(FoundryError, match="short_sale"):
        check_size(
            Limits(),
            delta=Decimal(-1),
            price=Decimal(1),
            held=Decimal(0),
            gross=Decimal(0),
            available=None,
            used=0,
            positions=0,
        )
    assert (
        Limits(maximum_spread_bps="0.00000001").wire()["maximum_spread_bps"]
        == "0.00000001"
    )
