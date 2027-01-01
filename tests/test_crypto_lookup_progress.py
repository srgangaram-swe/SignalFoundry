"""One failed order lookup must not hide a different order's late fill."""

from datetime import timedelta
from decimal import Decimal

import pytest

from signal_foundry.trading import crypto_runner as runner
from signal_foundry.trading.crypto_book import Unavailable
from tests import test_crypto_runner as fixture
from tests.test_crypto_liability import _ten


@pytest.mark.parametrize("unavailable_first", [True, False])
def test_one_failed_lookup_must_not_hide_a_later_fill(
    tmp_path, monkeypatch, unavailable_first
):
    w = _ten(tmp_path, monkeypatch, 100)
    venue = w.exchange
    w.step(2)
    assert w.value("AAA/USD") > 1
    venue.lose = "before"
    for _ in range(36):
        w.step()
        if len(w.ledger.lost()) == 2 and w.ledger.waiting() is None:
            break
    venue.lose = None
    assert len(venue.sent) == 3 and not w.ledger.waiting()
    runner.ask(w.ledger, fixture.OWNER, "exit", w.now)
    w.restart()
    orders = [t.order for t in w.ledger.lost()]
    assert len(orders) == 2
    last = w.ledger.state().looked
    turn = sorted(orders, key=lambda o: (o.client <= last, o.client))
    unavailable, delayed = turn if unavailable_first else reversed(turn)
    assert all(o.side == "buy" and o.client not in venue.orders for o in orders)
    # No earlier lookup saw the order. It now arrives at its original terms.
    venue.arrive(delayed)
    started, reported, original = w.now, [], venue.find

    def find(client):
        if client == unavailable.client and w.now - started < timedelta(minutes=11):
            raise Unavailable
        if client == delayed.client:
            reported.append(w.now - started)
        return original(client)

    venue.find = find
    for i in range(90):
        if i in (1, 7):
            w.restart()
        w.step()
        if w.now - started > timedelta(minutes=14):
            break
    assert reported and reported[0] < runner.GIVE_UP
    assert "untrusted" not in w.holds
    assert {t.order.client for t in w.ledger.lost()} == {unavailable.client}
    assert w.ledger.waiting() is None
    assert len(venue.sent) == 5 and all(o.side == "sell" for o in venue.sent[3:])
    assert len({o.client for o in venue.sent}) == 5
    assert all(w.sold(p) for p in venue.held)
    state = w.ledger.state()
    assert Decimal(state.cash.quantity) == venue.cash
    assert all(Decimal(state.coins[p].quantity) == q for p, q in venue.held.items())
