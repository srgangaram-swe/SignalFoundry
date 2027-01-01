"""A change of holdings must not count an existing high twice."""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

import pytest

from signal_foundry.trading.crypto_book import quote
from tests.test_crypto_liability import _ten


@pytest.mark.parametrize("mode", ["ordinary", "one", "reused", "restart", "confirmed"])
def test_start_a_new_high_after_a_different_coin_arrives(tmp_path, monkeypatch, mode):
    w = _ten(tmp_path, monkeypatch, 100)
    w.shares = dict.fromkeys(w.shares, 0.0)
    w.shares.update(AAAUSDT=0.1, BBBUSDT=0.05)
    first = "AAA/USD"
    second = "BBB/USD"
    w.step()
    assert w.ledger.waiting().order.pair == first
    stamp = w.now
    original = w.exchange.view
    reads = []

    def snapshot(pairs):
        v = original(pairs)
        c = v.coins[first]
        n = len(reads)
        if n < {"ordinary": 0, "one": 1}.get(mode, 3):
            price = Decimal(300)
            c = replace(
                c,
                bid=price,
                ask=price * Decimal("1.001"),
                quoted_at=w.now if mode == "confirmed" else stamp,
            )
        assert c.quoted_at <= v.at and quote(c, v.at)
        reads.append(
            (v.at, c.quoted_at, c.bid, tuple(p for p in pairs if w.exchange.held[p]))
        )
        return replace(v, coins={**v.coins, first: c})

    w.exchange.view = snapshot
    for i in range(10):
        if mode == "restart" and i in (2, 3):
            w.restart()
        w.step()
    assert reads[0][-1] == (first,) and reads[2][-1] == (first, second)
    assert reads[2][0] - reads[0][0] < timedelta(minutes=1)
    if mode in ("reused", "restart"):
        assert len({(r[1], r[2]) for r in reads[:3]}) == 1
    confirmed = mode == "confirmed"
    assert (Decimal(w.ledger.state().high) > 115) == confirmed, w.ledger.state().high
    assert ("loss" in w.holds) == confirmed
    assert len([o for o in w.exchange.sent if o.side == "sell"]) == 2 * int(confirmed)
