"""Read a restarted test ledger with a corrected clock. No external calls."""

from datetime import timedelta

import pytest

from signal_foundry.trading import crypto_desk as desk
from tests.test_crypto_runner import World


def saved(tmp_path):
    world = World(tmp_path)
    world.ready = False
    world.now += timedelta(hours=4)
    world.step()
    state = world.ledger.state()
    assert state.stepped is not None and state.valued == state.stepped
    assert not world.exchange.sent
    world.restart()
    world.messages.clear()
    return world, state.stepped


@pytest.mark.parametrize("step_after_correction", [False, True])
def test_watch_warns_if_the_last_healthy_read_is_in_the_future(
    tmp_path, step_after_correction
):
    world, then = saved(tmp_path)
    world.now = then - timedelta(hours=2)
    if step_after_correction:
        # A runner can still update its heartbeat while the account is unavailable.
        world.exchange.down = True
        world.step()
        assert world.ledger.state().stepped <= world.now
        world.restart()
        world.messages.clear()
    assert world.ledger.state().valued > world.now
    assert not world.exchange.sent
    assert desk.watch(world.ledger, world, world.now)
    assert len(world.messages) == 1


@pytest.mark.parametrize("age,expected", [(0, False), (90, False), (720, True)])
def test_watch_handles_normal_elapsed_time(tmp_path, age, expected):
    world, then = saved(tmp_path)
    assert desk.watch(world.ledger, world, then + timedelta(seconds=age)) is expected
    assert len(world.messages) == int(expected)
