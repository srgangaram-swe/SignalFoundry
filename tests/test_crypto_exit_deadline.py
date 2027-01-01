"""The first request establishes the exit clock, including time without a view."""

from datetime import timedelta
from decimal import Decimal as D

import pytest

from signal_foundry.trading.crypto_runner import ask
from tests import test_crypto_runner as site


@pytest.mark.parametrize(
    "scenario",
    [
        "no_fills",
        "outage",
        "reconnect",
        "repeat",
        "restart",
        "waiting_restart",
        "filled",
        "dust",
        "flat",
    ],
)
def test_warn_from_first_exit_if_last_proved_holding_remains_unsold(tmp_path, scenario):
    w = site.World(tmp_path)
    e = w.exchange
    w.shares["BBBUSDT"] = 0.0
    if scenario != "flat":
        w.step(9)
        assert w.value("AAA/USD") > 1 and not w.ledger.waiting()
    prefix = len(e.sent)
    w.messages.clear()
    start = w.now
    ask(w.ledger, site.OWNER, "exit", start)
    e.share = {"filled": D(1), "dust": D("0.99")}.get(scenario, D(0))
    # The recovered quote is less than an hour old. A separate price watchdog
    # would correctly remain silent. A confirmed holding still needs an alert.
    for offset in [*range(0, 3540, 120), 3540, 3550, 3599, 3601, 3611]:
        w.now = start + timedelta(seconds=offset)
        e.down = (
            scenario == "outage"
            or (scenario == "waiting_restart" and offset > 0)
            or (scenario in {"reconnect", "repeat", "restart"} and offset < 3540)
        )
        if offset == 3540:
            if scenario in {"restart", "waiting_restart"}:
                w.restart()
            if scenario == "repeat":
                ask(w.ledger, site.OWNER, "exit", w.now)
        w.runner.step()
        if offset < 3600:
            assert not any("deadline" in m for m in w.messages)
    assert "exit" in w.holds
    assert all(o.side == "sell" for o in e.sent[prefix:])
    material = scenario not in {"dust", "filled", "flat"}
    assert (w.value("AAA/USD") >= 1) == material
    if scenario == "dust":
        assert 0 < w.value("AAA/USD") < 1
    assert any("deadline" in m for m in w.messages) == material
