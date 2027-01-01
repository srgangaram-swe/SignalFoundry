"""An exit with a long history must not be killed on each new step.

The first missing sale follows the ordinary runner. The next 35 use the
ledger API to seed an equivalent history quickly. A separate full simulation
builds this history by stepping the runner only. All clocks and responses are
in-process fixtures.
"""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

import pytest

from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading import crypto_runner as runner
from tests import test_crypto_runner as fixture
from tests.test_crypto_liability import _ten

SECOND = timedelta(seconds=1)


def _history(folder, monkeypatch):
    world = _ten(folder, monkeypatch, 100)
    exchange, ledger = world.exchange, world.ledger
    world.step(20)
    assert len(exchange.sent) == 10 and not ledger.waiting()
    runner.ask(ledger, fixture.OWNER, "exit", world.now)
    exchange.lose = "before"
    for _ in range(20):
        world.step()
        if ledger.lost() and not ledger.waiting():
            break
    exchange.lose = None
    (absent,) = ledger.lost()
    assert absent.order.side == "sell" and absent.order.client not in exchange.orders
    for _ in range(35):
        world.now += 300 * SECOND
        order = replace(absent.order, client=ledger.client())
        ledger.claim(
            ledger.state(),
            order,
            fixture.START.date(),
            True,
            world.now,
            world.now + runner.CLAIM_AGE,
        )
        ticket = ledger.waiting()
        assert ticket is not None and ticket.order == order
        world.now += 130 * SECOND
        ledger.settle(ledger.state(), [(ticket, None)], world.now)
    world.now += 300 * SECOND
    world.restart()
    assert len(world.ledger.lost()) == 36
    assert all(not world.sold(pair) for pair in exchange.held)
    return world


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("seconds", [0.25, 3.95])
def test_history_checks_leave_time_to_sell_or_settle(
    tmp_path, monkeypatch, late, seconds
):
    world = _history(tmp_path, monkeypatch)
    exchange = world.exchange
    missing = [ticket.order for ticket in world.ledger.lost()]
    ids = {order.client for order in missing}
    assert len(ids) == 36 and not ids.intersection(exchange.orders)
    tail = missing[-1]
    if late:
        exchange.arrive(tail)
    after_late = exchange.cash
    original, seen = exchange.find, set()

    def lookup(client):
        if client in ids:
            world.now += timedelta(seconds=seconds)
            seen.add(client)
        return original(client)

    exchange.find = lookup
    before = len(exchange.sent)
    assert runner.CLAIM_AGE == 15 * SECOND and desk.STEP_LIMIT == 140
    for _ in range(40):
        start = world.now
        wait = world.runner.step()
        assert (
            world.now - start < desk.STEP_LIMIT * SECOND
        ), "history consumed the outer step timer before it could be disarmed"
        world.now += wait * SECOND
        left = {t.order.client for t in world.ledger.lost()}
        if late and tail.client not in left:
            assert tail.client in seen and left == ids - {tail.client}
            break
        if not late and len(exchange.sent) > before:
            assert left == ids
            break
    else:
        pytest.fail("no progress on matching positions or the late terminal report")
    assert all(o.side == "sell" and o.client not in ids for o in exchange.sent[before:])
    assert all(o.pair != tail.pair for o in exchange.sent[before:] if late)
    if late:
        state = world.ledger.state()
        assert after_late <= Decimal(state.cash.quantity) <= exchange.cash
        if not world.ledger.waiting():
            assert Decimal(state.cash.quantity) == exchange.cash
        assert Decimal(state.coins[tail.pair].quantity) == exchange.held[tail.pair]
    else:
        assert len(exchange.sent) == before + 1
