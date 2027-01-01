"""Synthetic exits must not depend on files for the next weekly decision."""

from datetime import timedelta
from decimal import Decimal

import pytest

from signal_foundry.trading.crypto_runner import ask
from tests import test_crypto_runner as fixture
from tests.test_crypto_liability import _ten


@pytest.mark.parametrize(
    "day,command,ready",
    [
        (5, "exit", False),
        (6, "exit", True),
        (6, "exit", False),
        (6, "loss", False),
        (6, "freeze", False),
    ],
)
def test_controls_take_priority_over_future_downloads(
    tmp_path, monkeypatch, day, command, ready
):
    w = _ten(tmp_path, monkeypatch, 100)
    w.step(27)
    assert len(w.exchange.sent) == 10 and not w.ledger.waiting()
    w.now = fixture.START + timedelta(days=day, hours=8)
    start = w.now
    warmed = []

    def warm(coins, when):
        warmed.append((w.now, when))
        return ready

    w.warm = warm
    if command == "loss":
        for name in w.exchange.price:
            w.exchange.price[name] = Decimal("80")
    else:
        ask(w.ledger, fixture.OWNER, command, w.now)
    count = 0
    while w.now < start + timedelta(minutes=6):
        if count in (1, 10) and command == "loss":
            w.restart()
        w.step()
        count += 1
        assert count < 200
    assert command in w.holds
    sales = [o.pair for o in w.exchange.sent if o.side == "sell"]
    if command == "freeze":
        assert not sales
    else:
        assert len(set(sales)) == 10, (sales, len(warmed))
        assert all(w.sold(p) for p in w.exchange.price)
