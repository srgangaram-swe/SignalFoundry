"""Use a fake clock and an in-memory HTTP peer to test partial fill evidence."""

import hashlib
import json
from contextlib import contextmanager
from datetime import timedelta
from email.utils import format_datetime

import pytest

from signal_foundry.trading import crypto_book as book
from signal_foundry.trading import crypto_broker as b
from signal_foundry.trading import crypto_desk as desk
from tests import test_crypto_broker as u
from tests import test_crypto_runner as t

A = "AAA/USD"
ACCOUNT = "invented-campaign-ledger"


class Panel:
    """A script of fake HTTP observations around one real local ticket."""

    def __init__(self, folder, monkeypatch):
        monkeypatch.setattr(t, "ACCOUNT", hashlib.sha256(ACCOUNT.encode()).hexdigest())
        w = self.world = t.World(folder)
        w.shares["BBBUSDT"] = 0.0
        self.peer = u.peer.__wrapped__(monkeypatch)
        monkeypatch.setattr(desk, "credentials", self.peer.keys)
        monkeypatch.setattr(b, "_now", lambda: w.now)
        self.monkeypatch = monkeypatch
        self.echo = None
        self.waited = False
        self.sending = False
        self.price_time = w.now

    def emit(self, body, status=200):
        raw = u.packet(body, status=status).replace(
            format_datetime(u.NOW, usegmt=True).encode(),
            format_datetime(self.world.now, usegmt=True).encode(),
            1,
        )
        self.peer.packets.append(raw)

    def view(self, working, observed=False, near_expiry=False):
        w = self.world
        pairset = w.ledger.campaign.pairs
        self.emit(
            u.account(
                id=ACCOUNT,
                cash="99990.0" if observed else "100000.0",
                non_marginable_buying_power="99900",
            )
        )
        qty = "0.09975"
        self.emit(
            [u.position(symbol=A, qty=qty, qty_available=qty)] if observed else []
        )
        self.emit(working)
        self.emit(
            [
                u.asset(p, min_trade_increment="0.000001", price_increment="0.000001")
                for p in pairset
            ]
        )
        self.price_time = w.now
        if near_expiry:
            self.price_time -= book.QUOTE_AGE - timedelta(seconds=1)
        self.emit(
            {
                "quotes": {
                    p: u.quote(bp=100, ap=100.1, t=self.price_time.isoformat())
                    for p in pairset
                }
            }
        )

    def requests(self, start=0):
        return [m.request()[1].split()[:2] for m in self.peer.wires[start:] if m.wire]

    def start(self, source, delay=None):
        w = self.world
        panel = self
        if source == "submit":

            class Fake(b.HTTPS):
                def post(self, order, claim):
                    panel.echo = u.accepted(**json.loads(b._body(order))) | dict(
                        status="partially_filled",
                        filled_qty="0.1",
                        filled_avg_price="100",
                    )
                    panel.emit(panel.echo)

                    def durable():
                        claim()
                        panel.sending = True

                    return super().post(order, durable)

            if delay is not None:
                original = w.ledger._open

                @contextmanager
                def busy_reader():
                    if self.sending and not self.waited:
                        self.waited = True
                        self.peer.elapsed += delay
                        w.now += timedelta(seconds=delay)
                    with original() as db:
                        yield db

                self.monkeypatch.setattr(w.ledger, "_open", busy_reader)
            w.runner.broker = desk.Paper(w.ledger, transport=Fake, clock=lambda: w.now)
            self.view([], near_expiry=delay is not None)
            w.runner.step()
            self.peer.packets.clear()
            assert self.echo and self.sending and w.ledger.waiting()
            if delay is not None:
                assert self.waited
                return
            assert [k for k, _ in self.requests()] == ["GET"] * 5 + ["POST"]
        else:
            w.exchange.lose = "before"
            w.step()
            assert w.ledger.waiting()
        order = w.ledger.waiting().order
        self.pending = u.accepted(**json.loads(b._body(order)))
        self.partial = self.pending | dict(
            status="partially_filled", filled_qty="0.1", filled_avg_price="100"
        )
        if source == "submit":
            assert self.echo == self.partial
        else:
            first = {"list": None, "increase": self.pending, "both": self.partial}[
                source
            ]
            w.runner.broker = desk.Paper(w.ledger, clock=lambda: w.now)
            assert self.observe(first, [self.partial]) == []
        assert w.ledger.waiting()
        w.restart()
        w.runner.broker = desk.Paper(w.ledger, clock=lambda: w.now)
        w.now = t.START + timedelta(seconds=41)

    def observe(self, lookup, open_rows, observed=False):
        prefix = len(self.peer.wires)
        if lookup is None:
            self.emit({"code": 40410000}, 404)
        else:
            self.emit(lookup)
        self.view(open_rows, observed)
        self.emit(b"", 204)
        self.world.step()
        self.peer.packets.clear()
        req = self.requests(prefix)
        assert [k for k, _ in req[:6]] == ["GET"] * 6
        assert all(k == "DELETE" for k, _ in req[6:])
        return [dest for k, dest in req[6:]]


@pytest.mark.parametrize("source", ["list", "increase", "submit", "both"])
@pytest.mark.parametrize("next_report", ["settle", "regress", "switch", "vanish"])
def test_a_reported_partial_fill_survives_restart(
    tmp_path, monkeypatch, source, next_report
):
    panel = Panel(tmp_path, monkeypatch)
    panel.start(source)
    w = panel.world
    if next_report == "settle":
        assert not panel.observe(panel.partial | dict(status="canceled"), [], True)
        assert not w.ledger.waiting()
        assert w.rows("SELECT result,filled FROM orders") == [("done", "0.1")]
        return
    if next_report == "regress":
        assert not panel.observe(panel.pending | dict(status="canceled"), [])
    elif next_report == "switch":
        other = panel.partial | dict(id=u.SECOND)
        assert not panel.observe(
            other, [other]
        ), "cancellation addressed to a different broker order"
    else:
        for _ in range(12):
            if not w.ledger.waiting() or "untrusted" in w.holds:
                break
            assert not panel.observe(None, [])
    assert (
        w.ledger.waiting()
    ), "a previously reported partial fill was released or marked absent"


@pytest.mark.parametrize("shrink", [False, True])
def test_smaller_open_report_cannot_authorize_cancel(tmp_path, monkeypatch, shrink):
    panel = Panel(tmp_path, monkeypatch)
    panel.start("both")
    writes = panel.observe(panel.partial, [panel.pending if shrink else panel.partial])
    assert panel.world.ledger.waiting()
    if shrink:
        assert not writes, "a later report regressed to zero"
    else:
        assert writes == ["/v2/orders/" + u.BID]


@pytest.mark.parametrize("delay", [0.25, 3])
def test_expiry_during_final_database_read(tmp_path, monkeypatch, delay):
    panel = Panel(tmp_path, monkeypatch)
    panel.start("submit", delay)
    fresh = panel.world.now - panel.price_time < book.QUOTE_AGE
    sent = any(method == "POST" for method, _ in panel.requests())
    assert fresh == (delay < 1)
    assert (
        sent == fresh
    ), "the last read of the ledger consumed the remaining life of the quote"
