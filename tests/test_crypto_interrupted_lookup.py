"""Keep a successful order observation when the rest of a step is interrupted."""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D

import pytest

from signal_foundry.trading import crypto_book as book
from signal_foundry.trading import crypto_runner as runner
from tests import test_crypto_runner as fixture


@pytest.mark.parametrize("interruption", ["normal", "outage", "pause", "pause_outage"])
@pytest.mark.parametrize("next_read", ["decrease", "switch", "agree"])
def test_valid_lookup_survives_an_interrupted_balance_read(
    tmp_path, interruption, next_read
):
    w = fixture.World(tmp_path)
    e = w.exchange
    e.lose = "before"
    w.shares["BBBUSDT"] = 0.0
    w.step()
    first = e.sent[0]
    e.lose = None
    assert w.ledger.waiting().order == first
    partial = book.Fill(first, False, D("0.1"), D("100.1"), "id-0")
    old_view = e.view
    old_find = e.find
    trace = []
    cancels = []

    def find(client):
        assert client == first.client
        trace.append("successful lookup")
        return partial

    def view(pairs):
        trace.append("view")
        if "pause" in interruption:
            runner.ask(w.ledger, fixture.OWNER, "pause", w.now)
        if "outage" in interruption:
            raise book.Unavailable
        return old_view(pairs)

    e.find = find
    e.view = view
    e.cancel = cancels.append
    w.step()
    assert trace == ["successful lookup", "view"]
    e.find = old_find
    e.view = old_view
    assert w.ledger.waiting() is not None
    assert not cancels
    w.restart()
    w.now = fixture.START + timedelta(seconds=41)
    if next_read == "agree":
        e.arrive(first)
    elif next_read == "switch":
        e.orders[first.client] = replace(partial, broker_id="id-1")
    else:
        e.orders[first.client] = replace(partial, done=True, quantity=D(0), price=D(0))
    w.step(2)
    assert not cancels, "an unrelated broker ID was targeted"
    assert e.sent == [first], "a replacement was attempted"
    if "pause" in interruption:
        assert "pause" in w.holds
    if next_read == "agree":
        assert not w.ledger.waiting() and not w.ledger.lost()
        assert w.ledger.state().coins[first.pair].held().quantity == e.held[first.pair]
        assert "untrusted" not in w.holds
    else:
        assert "untrusted" in w.holds or w.ledger.waiting() is not None
