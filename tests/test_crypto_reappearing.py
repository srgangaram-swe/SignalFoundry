"""A lost reply can reappear. Exercise the real parsers against a memory peer."""

import hashlib
import json
from decimal import Decimal as D
from email.utils import format_datetime

import pytest

from signal_foundry.trading import crypto_book as book
from signal_foundry.trading import crypto_broker as b
from signal_foundry.trading import crypto_desk as desk
from tests import test_crypto_broker as up
from tests import test_crypto_runner as fixture
from tests.test_crypto_liability import _lost

PAIR = "AAA/USD"
SYNTHETIC = "fictional-late-snapshot"


def response(order):
    return up.accepted(**json.loads(b._body(order)))


class Script:
    """Read through the adapter, record attempted writes without transmitting any."""

    def __init__(self, world, peer, first, other):
        self.w = world
        self.peer = peer
        self.first = first
        self.other = other
        self.writes = []
        self.lookup = None
        self.listed = []
        self.updated = False
        self.reads = []
        self.reopen()

    def reopen(self):
        self.reader = desk.Paper(self.w.ledger, clock=lambda: self.w.now)
        self.w.runner.broker = self

    def queue(self, value, status=200):
        packet = up.packet(value, status=status)
        packet = packet.replace(
            format_datetime(up.NOW, usegmt=True).encode(),
            format_datetime(self.w.now, usegmt=True).encode(),
            1,
        )
        self.peer.packets.append(packet)

    def find(self, client):
        assert not self.peer.packets
        if client == self.first.client:
            reply = self.lookup
        else:
            assert self.other and client == self.other.client
            reply = response(self.other) | dict(id=up.SECOND, status="canceled")
        if reply is None:
            self.queue({"code": 40410000}, 404)
        else:
            self.queue(reply)
        result = self.reader.find(client)
        self.reads.append(("find", client))
        return result

    def view(self, pairs):
        assert not self.peer.packets
        cash = "99990" if self.updated else "100000"
        self.queue(
            up.account(id=SYNTHETIC, cash=cash, non_marginable_buying_power="99900")
        )
        qty = "0.09975"
        self.queue(
            [up.position(symbol=PAIR, qty=qty, qty_available=qty)]
            if self.updated
            else []
        )
        self.queue(self.listed)
        self.queue(
            [
                up.asset(p, min_trade_increment="0.000001", price_increment="0.000001")
                for p in pairs
            ]
        )
        self.queue(
            {
                "quotes": {
                    p: up.quote(bp=100, ap=100.1, t=self.w.now.isoformat())
                    for p in pairs
                }
            }
        )
        result = self.reader.view(pairs)
        assert len(result.reports) == len(self.listed)
        self.reads.append(("view", len(result.reports)))
        return result

    def submit(self, order, claim):
        if order.pair == PAIR:
            used = self.w.ledger.spent(self.w.ledger.week().monday).get(PAIR, D(0))
            self.writes.append(("spend", (used, order.quantity * order.limit)))
        else:
            self.writes.append(("other", order.pair))
        raise book.Unavailable

    def cancel(self, broker_id):
        self.writes.append(("cancel", broker_id))


@pytest.mark.parametrize(
    "source", ["listing", "lookup", "both", "terminal", "other_waiting"]
)
@pytest.mark.parametrize("later", ["decrease", "different", "agree"])
def test_absence_does_not_erase_a_later_observation(
    tmp_path, monkeypatch, source, later
):
    monkeypatch.setattr(
        fixture, "ACCOUNT", hashlib.sha256(SYNTHETIC.encode()).hexdigest()
    )
    w = fixture.World(tmp_path)
    overlap = source == "other_waiting"
    if not overlap:
        w.shares["BBBUSDT"] = 0.0
    first = _lost(w)
    assert len(w.ledger.lost()) == 1
    other = None
    if overlap:
        w.exchange.lose = "before"
        w.step()
        if w.ledger.waiting():
            other = w.ledger.waiting().order
            assert other.pair == "BBB/USD"
    peer = up.peer.__wrapped__(monkeypatch)
    monkeypatch.setattr(desk, "credentials", peer.keys)
    monkeypatch.setattr(b, "_now", lambda: w.now)
    s = Script(w, peer, first, other)
    pending = response(first)
    partial = pending | dict(
        status="partially_filled", filled_qty="0.1", filled_avg_price="100"
    )
    row = pending if later == "different" and source != "terminal" else partial
    if source == "terminal":
        s.lookup = row | dict(status="canceled")
    if source in {"listing", "both", "other_waiting"}:
        s.listed = [row]
    if source in {"lookup", "both"}:
        s.lookup = row
    w.step()
    assert not peer.packets
    if s.listed:
        assert ("view", 1) in s.reads
    else:
        assert ("find", first.client) in s.reads
    w.restart()
    s.reopen()
    s.listed = []
    s.updated = later == "agree" or (source == "terminal" and later == "different")
    s.lookup = (partial if s.updated else pending) | dict(status="canceled")
    if later == "different":
        s.lookup["id"] = "00000000-0000-4000-8000-000000000003"
    w.step(5)
    assert not peer.packets
    attempts = [item for op, item in s.writes if op == "spend"]
    assert not any(op == "cancel" and item != up.BID for op, item in s.writes)
    if later == "agree":
        for used, amount in attempts:
            assert used == D(10) and amount + used <= w.ledger.week().most[PAIR]
        assert "untrusted" not in w.holds and not w.ledger.lost()
        assert w.ledger.state().coins[PAIR].held().quantity == D("0.09975")
    else:
        assert not attempts, "new instructions despite conflicting reports"
        assert (
            "untrusted" in w.holds
            or w.ledger.lost()
            or (w.ledger.waiting() and w.ledger.waiting().order == first)
        )
