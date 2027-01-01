"""Check the computer rules: any doubt stops purchases, and nothing sells."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from signal_foundry.trading.control.host import (
    MAX_AGE,
    MAX_CLOCK_ERROR,
    MAX_GAP,
    Reading,
    Verdict,
    Watch,
    apply,
    assess,
)
from signal_foundry.trading.control.state import Facts, Hold, Holds, Market, Orders

NOON = datetime(2027, 1, 5, 17, tzinfo=UTC)
FINE = Reading(NOON, True, True, True, timedelta())
GOOD = Facts(Market.OPEN, True, True, Orders.NONE, True)
CLEAR = Holds(schema_version="paper-holds-2", revision=0, active=())
READY = Verdict(
    at=NOON,
    revision=0,
    ready=True,
    interrupted=False,
    on_battery=False,
)


def test_good_reading_is_ready():
    assert assess(Watch(), FINE, 0) == (Watch(last=NOON), READY)


@pytest.mark.parametrize(
    "change",
    [
        {"mains_power": False},
        {"sleep_blocked": False},
        {"online": False},
        {"clock_error": None},
        {"clock_error": MAX_CLOCK_ERROR + timedelta(microseconds=1)},
        {"clock_error": -MAX_CLOCK_ERROR - timedelta(microseconds=1)},
    ],
)
def test_any_doubt_is_not_ready(change):
    assert not assess(Watch(), replace(FINE, **change), 0)[1].ready


def test_clock_error_at_the_limit_is_accepted():
    for error in (MAX_CLOCK_ERROR, -MAX_CLOCK_ERROR):
        assert assess(Watch(), replace(FINE, clock_error=error), 0)[1].ready


@pytest.mark.parametrize(
    ("gap", "interrupted"),
    [
        (timedelta(), False),
        (MAX_GAP, False),
        (MAX_GAP + timedelta(seconds=1), True),
        (-timedelta(seconds=1), True),
    ],
)
def test_sleep_or_a_moved_clock_is_noticed(gap, interrupted):
    verdict = assess(Watch(last=NOON - gap), FINE, 0)[1]
    assert (verdict.interrupted, verdict.ready) == (interrupted, not interrupted)


def test_battery_power_stops_purchases_and_never_sells():
    # The owner holds shares for days, so an unplugged Mac must not sell them.
    battery = replace(FINE, mains_power=False)
    watch, holds = Watch(), CLEAR
    for minute in range(30):
        now = NOON + timedelta(minutes=minute)
        watch, verdict = assess(watch, replace(battery, at=now), holds.revision)
        assert verdict.on_battery and not verdict.ready
        holds = apply(holds, GOOD, verdict, now)
        assert holds.reasons == {"host"}


def test_reading_rejects_loose_values():
    # The text "false" once counted as true.
    with pytest.raises(ValueError, match="timezone"):
        replace(FINE, at=datetime(2027, 1, 5, 12))
    for name in ("mains_power", "sleep_blocked", "online"):
        for value in ("false", 1, None):
            with pytest.raises(TypeError):
                replace(FINE, **{name: value})


def test_bad_reading_adds_one_host_hold_and_a_good_one_lifts_it():
    bad = replace(READY, ready=False)
    holds = apply(CLEAR, GOOD, bad, NOON)
    assert holds.reasons == {"host"}
    again = apply(holds, GOOD, bad, NOON)
    assert again.active == holds.active and again.revision > holds.revision
    fresh = replace(READY, revision=holds.revision)
    assert not apply(holds, GOOD, fresh, NOON + MAX_AGE).active
    assert apply(CLEAR, GOOD, READY, NOON) == CLEAR


def test_an_old_good_reading_lifts_nothing():
    # A verdict from before the fault once cleared it.
    holds = apply(CLEAR, GOOD, replace(READY, ready=False), NOON)
    fresh = replace(READY, revision=holds.revision)
    second = timedelta(seconds=1)
    assert apply(holds, GOOD, READY, NOON) == holds
    assert apply(holds, GOOD, fresh, NOON + MAX_AGE + second) == holds
    assert apply(holds, GOOD, fresh, NOON - second) == holds


def test_sleep_also_asks_for_reconciliation_that_mains_power_cannot_clear():
    slept = replace(READY, ready=False, interrupted=True)
    holds = apply(CLEAR, GOOD, slept, NOON)
    assert holds.reasons == {"host", "restart"}
    assert apply(
        holds, GOOD, replace(READY, revision=holds.revision), NOON
    ).reasons == {"restart"}


@pytest.mark.parametrize("reason", ["freeze", "untrusted"])
def test_good_computer_never_loosens_a_freeze(reason):
    holds = CLEAR.add(Hold(reason="host")).add(Hold(reason=reason))
    assert apply(holds, GOOD, replace(READY, revision=holds.revision), NOON) == holds


def test_a_clock_change_neither_hides_nor_invents_a_gap():
    # Local times in one zone subtract as wall-clock readings.
    zone = ZoneInfo("America/New_York")
    before = datetime(2026, 11, 1, 1, 17, tzinfo=zone)
    hour_later = datetime(2026, 11, 1, 1, 17, 7, tzinfo=zone, fold=1)
    _, late = assess(Watch(before), replace(FINE, at=hour_later), 0)
    assert late.interrupted
    spring = datetime(2027, 3, 14, 1, 59, 32, tzinfo=zone)
    minute_later = datetime(2027, 3, 14, 3, 0, 32, tzinfo=zone)
    _, steady = assess(Watch(spring), replace(FINE, at=minute_later), 0)
    assert steady.ready
    held = CLEAR.add(Hold(reason="host"))
    _, old = assess(Watch(), replace(FINE, at=before), held.revision)
    assert old.ready and apply(held, GOOD, old, hour_later) == held


def test_a_time_without_a_zone_is_refused():
    naive = NOON.replace(tzinfo=None)
    with pytest.raises(ValueError, match="explicit timezone"):
        assess(Watch(naive), FINE, 0)
    held = CLEAR.add(Hold(reason="host"))
    _, fresh = assess(Watch(), FINE, held.revision)
    with pytest.raises(ValueError, match="explicit timezone"):
        apply(held, GOOD, fresh, naive)
