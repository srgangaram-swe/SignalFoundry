"""Exercise the Monday decision boundary using an invented clock and account."""

from datetime import timedelta

import pytest

from signal_foundry.trading import crypto_desk as desk
from signal_foundry.trading import crypto_runner
from signal_foundry.trading.crypto_feed import Feed
from tests.test_crypto_runner import START, World


def _advance(world, until):
    for _ in range(1800):
        if world.now >= until:
            return
        world.step()
    raise AssertionError("The simulated clock stopped advancing")


@pytest.mark.parametrize("invested", [False, True], ids=["first", "held"])
def test_a_missed_week_warns_even_with_current_account_quotes(
    tmp_path, invested, monkeypatch
):
    # This exercises the live code path with invented network responses, no sockets.
    monkeypatch.setattr(crypto_runner, "_SYNC", 0)
    world = World(tmp_path)
    monday = START
    if invested:
        world.step(12)
        assert world.ledger.week().monday == START.date()
        monday += timedelta(days=7)
        world.now = monday - timedelta(minutes=20)
        _advance(world, monday)
        assert not world.holds
    world.messages.clear()
    before = len(world.exchange.sent)
    requests = []

    def unpublished(path):
        requests.append(path)
        return None

    world.runner.prices = Feed(tmp_path / "prices", get=unpublished)
    _advance(world, monday + timedelta(days=1, minutes=3))
    assert requests and len(world.exchange.sent) == before
    report = desk.status(world.ledger, world.now)
    assert bool(report["held"]) == invested
    assert report["last_decision"] == (START.date().isoformat() if invested else None)
    assert world.now - world.ledger.state().valued <= timedelta(minutes=2)
    notices = len(world.messages)
    world.restart()
    watching = desk.watch(world.ledger, world, world.now)
    print(
        "held",
        len(report["held"]),
        "attempts",
        len(requests),
        "last",
        report["last_decision"],
        "alerts",
        notices,
        "watch",
        watching,
        "holds",
        report["holds"],
    )
    assert notices or watching, "The entire decision window passed silently"


def test_valid_monday_can_finish_before_the_cutoff(tmp_path):
    world = World(tmp_path)
    world.now = START + timedelta(hours=23, minutes=40)
    world.ready = False
    world.step(8)
    assert world.ledger.week() is None and not world.exchange.sent
    world.ready = True
    _advance(world, START + timedelta(days=1, minutes=3))
    assert world.ledger.week().monday == START.date()
    assert [o.side for o in world.exchange.sent] == ["buy", "buy"]
    assert not desk.watch(world.ledger, world, world.now)
