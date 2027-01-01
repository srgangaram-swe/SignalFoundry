"""Check expiry and cancellation evidence with an in-memory paper account."""

import hashlib
import json
from datetime import timedelta
from email.utils import format_datetime

import pytest

from signal_foundry.trading import crypto_book as book
from signal_foundry.trading import crypto_broker as b
from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading.crypto_runner import ask
from tests import test_crypto_broker as u
from tests import test_crypto_runner as t

A, B = "AAA/USD", "BBB/USD"
sec = timedelta(seconds=1)
account = "offline-campaign"


@pytest.mark.parametrize(
    "scenario",
    [
        "normal",
        "old",
        "before",
        "after",
        "accounted-delay",
        "stale-during-commit",
        "past-window",
        "restore",
    ],
)
def test_expiry_and_ticket_before_dispatch(tmp_path, scenario):
    out = tmp_path
    folder = out / scenario
    folder.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(t, "ACCOUNT", hashlib.sha256(account.encode()).hexdigest())
        w = t.World(folder)
        peer = u.peer.__wrapped__(mp)
        mp.setattr(desk, "credentials", peer.keys)
        mp.setattr(b, "_now", lambda: w.now)
        pairs = w.ledger.campaign.pairs
        trace = []

        def reply(*rows):
            for row in rows:
                peer.packets.append(
                    u.packet(row).replace(
                        format_datetime(u.NOW, usegmt=True).encode(),
                        format_datetime(w.now, usegmt=True).encode(),
                        1,
                    )
                )

        def panel():
            quotes = {p: u.quote(bp=100, ap=100.1, t=w.now.isoformat()) for p in pairs}
            listings = [u.asset(p) for p in pairs]
            if scenario in (
                "old",
                "stale-during-commit",
                "accounted-delay",
                "past-window",
            ):
                quotes[pairs[0]]["t"] = (
                    w.now - book.QUOTE_AGE + timedelta(seconds=1)
                ).isoformat()

            reply(
                u.account(
                    id=account, cash="100000", non_marginable_buying_power="100000"
                ),
                [],
                [],
                listings,
                {"quotes": quotes},
            )

        class Fake(b.HTTPS):
            def post(self, order, claim):
                trace.append("pre-claim")
                if scenario == "before":
                    ask(w.ledger, t.OWNER, "freeze", w.now)
                if scenario == "old":
                    peer.elapsed += 3
                    w.now += timedelta(seconds=3)
                if scenario == "restore":
                    image = (folder / "ledger.sqlite").read_bytes()

                def after():
                    claim()
                    assert w.ledger.waiting().order == order
                    trace.append("committed")
                    if scenario in (
                        "stale-during-commit",
                        "accounted-delay",
                        "past-window",
                    ):
                        delay = {"accounted-delay": 0.25, "past-window": 16}.get(
                            scenario, 3
                        )
                        w.now += timedelta(seconds=delay)
                        peer.elapsed += delay
                        trace.append("quote age " + str(179 + delay))
                    if scenario == "restore":
                        assert (
                            folder.resolve().parent == out
                            and not (folder / "ledger.sqlite").is_symlink()
                        )
                        path = folder / "simulated-backup.sqlite"
                        path.write_bytes(image)
                        path.chmod(0o600)
                        path.replace(folder / "ledger.sqlite")
                        assert w.ledger.waiting() is None
                        trace.append("fixture-reverted-no-ticket")
                    if scenario == "after":
                        ask(w.ledger, t.OWNER, "freeze", w.now)
                        trace.append("freeze")
                        assert "freeze" in w.holds

                reply(u.accepted(**json.loads(b._body(order))))
                return super().post(order, after)

        paper = desk.Paper(w.ledger, transport=Fake, clock=lambda: w.now)
        w.runner.broker = paper
        panel()
        w.runner.step()
        calls = [m.request()[1].split()[0] for m in peer.wires if m.wire]
        assert calls[:5] == ["GET"] * 5 and all(c == "POST" for c in calls[5:])

        assert calls.count("POST") == int(
            scenario in ("normal", "accounted-delay")
        ), trace


@pytest.mark.parametrize(
    "name",
    [
        "baseline",
        "wrong-lookup",
        "settled",
        "disagree-id",
        "disagree-pair",
        "disagree-qty",
        "terminal-conflict",
        "switch-id",
        "regression",
    ],
)
def test_proof_before_cancel_or_release(tmp_path, monkeypatch, name):
    monkeypatch.setattr(t, "ACCOUNT", hashlib.sha256(b"sim-demo").hexdigest())
    w = t.World(tmp_path)
    w.shares["BBBUSDT"] = 0.0
    w.exchange.lose = "before"
    w.step()
    assert w.ledger.waiting() is not None
    o = w.ledger.waiting().order
    assert o.pair == A
    pairset = w.ledger.campaign.pairs
    obs = []
    with pytest.MonkeyPatch.context() as mp:
        peer = u.peer.__wrapped__(mp)
        mp.setattr(desk, "credentials", peer.keys)
        mp.setattr(b, "_now", lambda: w.now)
        w.runner.broker = desk.Paper(w.ledger)

        def step(lookup, working, observed=False):
            prefix = len(peer.wires)

            def send(body, status=200):
                raw = u.packet(body, status=status).replace(
                    format_datetime(u.NOW, usegmt=True).encode(),
                    format_datetime(w.now, usegmt=True).encode(),
                    1,
                )
                peer.packets.append(raw)

            send(lookup)
            qty = "0.09975"
            send(
                u.account(
                    id="sim-demo",
                    cash="99990.0" if observed else "100000.0",
                    non_marginable_buying_power="99900",
                )
            )
            send([u.position(symbol=A, qty=qty, qty_available=qty)] if observed else [])
            send(working)
            send(
                [
                    u.asset(
                        p, min_trade_increment="0.000001", price_increment="0.000001"
                    )
                    for p in pairset
                ]
            )
            send(
                {
                    "quotes": {
                        p: u.quote(bp=100, ap=100.1, t=w.now.isoformat())
                        for p in pairset
                    }
                }
            )
            send(b"", 204)
            w.step()
            peer.packets.clear()
            writes = []
            for m in peer.wires[prefix:]:
                if not m.wire:
                    continue
                _, row, body = m.request()
                if row.startswith("DELETE "):
                    assert not body
                    writes.append(1 if u.BID in row else 2)
                else:
                    assert row.startswith("GET ")
            obs.append(
                dict(
                    held=sorted(w.holds),
                    ticket=bool(w.ledger.waiting()),
                    cancels=writes,
                    reports=w.rows(
                        "SELECT pair,result,filled FROM orders ORDER BY number"
                    ),
                )
            )

        matched = u.accepted(**json.loads(b._body(o)))
        partial = matched | dict(
            status="partially_filled", filled_qty="0.1", filled_avg_price="100"
        )
        if name in ("regression", "settled", "switch-id"):
            step(
                partial if name != "switch-id" else matched,
                [partial if name != "switch-id" else matched],
            )
            assert w.ledger.waiting()
        w.now = t.START + 41 * sec
        if name == "baseline":
            step(matched, [matched])
        if name == "disagree-id":
            step(matched, [matched | dict(id=u.SECOND)])
        if name == "disagree-pair":
            step(matched, [matched | dict(symbol=B)])
        if name == "disagree-qty":
            step(matched, [matched | dict(qty="0.50")])
        if name == "terminal-conflict":
            step(matched | dict(status="canceled"), [matched])
        if name == "switch-id":
            new = matched | dict(id=u.SECOND)
            step(new, [new])
        if name == "regression":
            step(matched | dict(status="canceled"), [])
        if name == "settled":
            step(partial | dict(status="canceled"), [], True)
        if name == "wrong-lookup":
            step(matched | dict(symbol=B), [matched])
    last = obs[-1]
    if name == "settled":
        assert last["reports"] == [(A, "done", "0.1")]
        assert not last["ticket"]
    else:
        assert last["ticket"]
    if name == "wrong-lookup":
        assert "untrusted" in last["held"]
    if name == "baseline":
        assert last["cancels"] == [1]
    else:
        assert not any(step["cancels"] for step in obs)
