"""A held Bitcoin position near its target should survive a wider spread."""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

import pytest

from signal_foundry.trading.crypto_book import goals
from tests.test_crypto_bitcoin import PAIR, Bitcoin
from tests.test_crypto_runner import START


@pytest.mark.parametrize(
    ("fraction", "keep"), [("0.91", False), ("0.97", True), ("1", True)]
)
def test_partial_fills_either_side_of_the_daily_threshold(
    tmp_path, monkeypatch, fraction, keep
):
    btc = Bitcoin(tmp_path)
    btc.exchange.share = Decimal(fraction)
    btc.step(2)
    assert btc.sides == ["buy"] and not btc.ledger.waiting()
    held = btc.exchange.held[PAIR]
    read = btc.exchange.view

    def wide_spread(pairs):
        view = read(pairs)
        coin = view.coins[PAIR]
        return replace(
            view, coins={PAIR: replace(coin, ask=coin.bid * Decimal("1.04"))}
        )

    # The bid is unchanged. A higher midpoint can make a fully invested
    # position look overweight, even though the Bitcoin signal did not change.
    monkeypatch.setattr(btc.exchange, "view", wide_spread)
    btc.now = START + timedelta(days=1, hours=3)
    btc.restart()
    btc.step(3)
    view = wide_spread((PAIR,))
    total = Decimal(btc.ledger.state().total)
    raw = goals({PAIR: 1.0}, total, view, top=1.0)[PAIR]
    assert (held >= Decimal("0.95") * raw) is keep
    assert btc.ledger.week().monday == btc.now.date()
    assert btc.ledger.week().goals[PAIR] == (held if keep else raw)
    assert btc.sides == ["buy"]
