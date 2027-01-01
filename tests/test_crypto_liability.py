"""Keep cash reserved for missing orders through expiry, exit and late fills."""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D

import pytest

from signal_foundry.trading.crypto_desk import status
from signal_foundry.trading.crypto_runner import Ledger, ask
from tests import test_crypto_runner as fixture

AAA, BBB = "AAA/USD", "BBB/USD"


def _lost(w):
    w.exchange.lose = "before"
    w.step()
    w.exchange.lose = None
    assert w.ledger.waiting()
    original = w.exchange.sent[0]
    assert original.pair == AAA and original.side == "buy"
    for _ in range(16):
        if w.ledger.waiting() is None:
            break
        w.step()
    return original


@pytest.mark.parametrize("restart", [False, True])
def test_pending_liability_survives_week_change(tmp_path, restart):
    w = fixture.World(tmp_path)
    w.shares["BBBUSDT"] = 0.0
    original = _lost(w)
    w.now = fixture.START + timedelta(days=7)
    if restart:
        w.restart()
    for _ in range(6):
        w.step()
        if len(w.exchange.sent) > 1:
            break
    w.exchange.arrive(original)
    assert w.value(AAA) <= D(50)
    assert w.exchange.sent == [original]


def test_exit_does_not_report_flat_with_unresolved_entry(tmp_path):
    w = fixture.World(tmp_path)
    w.shares["BBBUSDT"] = 0.0
    original = _lost(w)
    ask(w.ledger, fixture.OWNER, "exit", w.now)
    w.step(2)
    assert status(w.ledger, w.now)["orders_never_found"] == 1
    w.exchange.arrive(original)
    w.step(20)
    assert w.sold(AAA) and status(w.ledger, w.now)["orders_never_found"] == 0


def test_partial_purchase_uses_the_weekly_dollar_allowance(tmp_path):
    w = fixture.World(tmp_path)
    w.exchange.price[BBB] = D(100)
    w.step()
    w.step()
    assert w.ledger.waiting() is None
    w.exchange.price[BBB] = D(120)
    w.exchange.share = D("0.5")
    w.step()
    assert w.exchange.sent[-1].pair == BBB
    w.exchange.price[BBB] = D(100)
    w.exchange.share = None
    w.step(6)
    cost = sum(
        f.quantity * f.price
        for f in w.exchange.orders.values()
        if f.order.side == "buy" and f.order.pair == BBB
    )
    assert cost <= w.ledger.week().most[BBB]


def _ten(tmp_path, monkeypatch, capital):
    names = tuple(c * 3 for c in "ABCDEFGHIJ")
    pairs = tuple(c + "/USD" for c in names)
    sources = tuple(c + "USDT" for c in names)

    class Ten(fixture.Exchange):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.held = dict.fromkeys(pairs, D(0))
            self.price = dict.fromkeys(pairs, D(100))

    monkeypatch.setattr(fixture, "COINS", sources)
    monkeypatch.setattr(fixture, "Exchange", Ten)
    w = fixture.World(tmp_path)
    if capital != w.ledger.campaign.capital:
        campaign = w.ledger.campaign.model_copy(update={"capital": capital})
        w.folder = tmp_path / "smaller"
        w.folder.mkdir()
        Ledger.create(
            w.folder / "ledger.sqlite", campaign, w.exchange.view(pairs), w.now
        )
        w.restart()
    w.shares = dict.fromkeys(sources, 0.1)
    return w


@pytest.mark.parametrize("capital", [100, 500])
@pytest.mark.parametrize("price", [100, 106, 120])
def test_delayed_fill_never_spends_other_cash(tmp_path, monkeypatch, capital, price):
    w = _ten(tmp_path, monkeypatch, capital)
    start = w.exchange.cash
    original = _lost(w)
    w.exchange.price[BBB] = D(price)
    w.exchange.share = D("0.5")
    w.step()
    w.exchange.price[BBB] = D(100)
    w.exchange.share = None
    for _ in range(30):
        w.step()
        if w.exchange.sent[-1].pair == "JJJ/USD" and not w.ledger.waiting():
            break
    w.exchange.arrive(original)
    assert w.exchange.cash - start + capital >= 0
    assert len({o.client for o in w.exchange.sent if o.pair == AAA}) == 1


@pytest.mark.parametrize("case", ["single-high", "repeated-low", "recovery"])
def test_one_bad_quote_cannot_force_sale(tmp_path, case):
    w = fixture.World(tmp_path)
    w.shares["BBBUSDT"] = 0.0
    w.step(4)
    if case != "single-high":
        w.exchange.price[AAA] = D(300)
        w.step(2)
    original, stamp = w.exchange.view, w.now

    def outlier(pairs):
        view = original(pairs)
        if case != "repeated-low" and w.now != stamp:
            return view
        price = D(300 if case == "single-high" else 100)
        bad = replace(
            view.coins[AAA], bid=price, ask=price * D("1.001"), quoted_at=stamp
        )
        return replace(view, coins={**view.coins, AAA: bad})

    w.exchange.view = outlier
    w.step(3)
    assert not any(o.side == "sell" for o in w.exchange.sent)
