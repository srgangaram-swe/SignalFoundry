"""A handover cannot silently discard fees already earned by the prior exchange.

Every fill is immediate. All cash fees in the first campaign are posted
together, either before retirement, or after the next campaign has bought.
Use only the in-memory exchange and the temporary SQLite ledgers.
"""

from decimal import Decimal

import pytest

from signal_foundry.boundary import FoundryError
from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading.crypto_runner import ask
from tests import test_crypto_runner as fixture
from tests.test_crypto_liability import _ten


@pytest.mark.parametrize("phase", ["same", "before", "after", "unexpected"])
def test_previous_sale_fee_stays_reconcilable(tmp_path, monkeypatch, phase):
    w = _ten(tmp_path, monkeypatch, 100)
    venue = w.exchange

    def start(campaign):
        path = tmp_path / (campaign.identity[:8] + ".json")
        path.write_text(campaign.model_dump_json())
        path.chmod(0o600)
        w.folder = tmp_path / "one"
        desk.new(w.folder, path, venue, campaign.code, w.now)
        w.restart()
        assert w.ledger.campaign == campaign

    old = w.ledger.campaign
    start(old)
    fees = []
    charge = venue.charge

    def defer_sale_fees():
        fees.extend((k, v) for k, v in venue.fees if k == "cash")
        venue.fees[:] = [(k, v) for k, v in venue.fees if k != "cash"]
        charge()

    def apply():
        venue.fees.extend(fees)
        charge()

    w.step(21)
    assert len(venue.sent) == 10 and not w.ledger.waiting()
    venue.charge = defer_sale_fees
    ask(w.ledger, fixture.OWNER, "exit", w.now)
    w.step(21)
    assert len(venue.sent) == 20 and all(w.sold(p) for p in venue.price)
    assert not w.ledger.lost() and not w.ledger.waiting()
    venue.charge = charge
    room = w.ledger.state().cash.held().room
    assert room >= sum(q for k, q in fees) > 0
    if phase == "before":
        apply()
    if phase == "same":
        w.restart()
    else:
        try:
            start(old.model_copy(update={"approved": "second synthetic plan"}))
        except FoundryError as e:
            # An explicit handover hold is also safe. Keep the predecessor.
            assert e.code in {"crypto_active", "crypto_start", "crypto_unsettled"}
            w.restart()
            assert w.ledger.campaign == old
            return
        w.step(21)
        assert not w.ledger.waiting()
        assert len([o for o in venue.sent if o.side == "buy"]) == 20
    if phase == "unexpected":
        venue.cash -= room + Decimal("1")
        w.step()
        assert w.ledger.state().odd_since is not None
        return
    if phase != "before":
        apply()
    w.step()
    if phase != "same":
        ask(w.ledger, fixture.OWNER, "exit", w.now)
        w.step(25)
    assert w.ledger.state().odd_since is None
    assert "untrusted" not in w.holds
    assert all(w.sold(p) for p in venue.price)
