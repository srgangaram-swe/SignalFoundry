"""Paper controls only. No network, journals, credentials, or real orders."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from signal_foundry.trading.control.alerts import Outcome, settle
from signal_foundry.trading.control.host import (
    MAX_AGE,
    Reading,
    Verdict,
    Watch,
    apply,
    assess,
)
from signal_foundry.trading.control.state import (
    Facts,
    Hold,
    Holds,
    Market,
    Orders,
    permissions,
)

START = datetime(2027, 1, 5, 17, tzinfo=UTC)
SEC = timedelta(seconds=1)
FLAT = Facts(Market.OPEN, True, True, Orders.NONE, True)
HELD = replace(FLAT, flat=False)
CLEAR = Holds(schema_version="paper-holds-2", revision=0, active=())
HEALTHY = Reading(START, True, True, True, timedelta())


def verdict(revision: int, second: int, healthy: bool) -> Verdict:
    sample = replace(HEALTHY, at=START + second * SEC, online=healthy)
    return assess(Watch(), sample, revision)[1]


def blocked() -> Holds:
    return apply(CLEAR, FLAT, verdict(0, -1, False), START)


@pytest.mark.parametrize(
    "sample",
    [
        replace(HEALTHY, online=False),
        replace(HEALTHY, mains_power=False),
        replace(HEALTHY, sleep_blocked=False),
        replace(HEALTHY, clock_error=None),
        replace(HEALTHY, clock_error=SEC * 3),
    ],
    ids=["offline", "unplugged", "sleep", "unknown-clock", "wrong-clock"],
)
def test_new_fault_invalidates_already_sampled_recovery(sample: Reading) -> None:
    prior = blocked()
    delayed = verdict(prior.revision, 0, True)
    reading = replace(sample, at=START + SEC)
    failure = assess(Watch(last=START), reading, prior.revision)[1]
    newer = apply(prior, FLAT, failure, reading.at)
    final = apply(newer, FLAT, delayed, START + 2 * SEC)
    assert not permissions(final, FLAT).buy
    assert final == newer and newer.reasons == {"host"}
    assert newer.revision > prior.revision
    assert permissions(final, HELD).sell
    fresh = verdict(final.revision, 3, True)
    assert permissions(apply(final, FLAT, fresh, fresh.at), FLAT).buy


def test_distinct_failure_may_start_before_prior_one_finishes() -> None:
    # Both probes read revision zero before checking hardware.
    first = verdict(0, 0, False)
    slow = verdict(0, 2, False)
    held = apply(CLEAR, FLAT, first, START)
    healthy = verdict(held.revision, 1, True)
    newer = apply(held, FLAT, slow, slow.at)
    final = apply(newer, FLAT, healthy, START + SEC * 3)
    assert not permissions(final, FLAT).buy
    assert final.reasons == {"host"} and newer.revision > held.revision


def test_same_timestamp_does_not_identify_a_check() -> None:
    # An observation timestamp can be coarser than two separate operations.
    prior = blocked()
    recovery = verdict(prior.revision, 0, True)
    fault = verdict(prior.revision, 0, False)
    newer = apply(prior, FLAT, fault, START)
    assert not permissions(apply(newer, FLAT, recovery, START), FLAT).buy


def test_next_good_reading_can_clear_only_host() -> None:
    for reason in ("data", "alerts", "restart", "loss", "exit", "overnight", "mandate"):
        state = blocked().add(Hold(reason=reason))
        fresh = verdict(state.revision, 1, True)
        restored = apply(state, FLAT, fresh, fresh.at)
        assert restored.reasons == {reason}
        assert not permissions(restored, FLAT).buy
        assert permissions(restored, HELD).sell


def test_an_alert_cannot_recover_across_a_new_host_fault() -> None:
    held = settle(blocked(), FLAT, Outcome.FAILED, 1)
    failure = verdict(held.revision, 2, False)
    newer = apply(held, FLAT, failure, failure.at)
    finished = settle(newer, FLAT, Outcome.ACCEPTED, held.revision)
    assert finished.reasons == {"host", "alerts"}
    assert not permissions(finished, FLAT).buy


def test_unrelated_message_failure_invalidates_a_good_host_check() -> None:
    held = blocked()
    ready = verdict(held.revision, 0, True)
    newer = settle(held, FLAT, Outcome.FAILED, held.revision)
    assert apply(newer, FLAT, ready, START) == newer


def test_older_frozen_and_future_readings_do_not_release() -> None:
    for held in (blocked(), blocked().add(Hold(reason="freeze"))):
        fresh = verdict(held.revision, 0, True)
        for age in (-SEC, MAX_AGE + timedelta(microseconds=1)):
            assert apply(held, FLAT, fresh, START + age) == held
    for label in ("freeze", "untrusted"):
        frozen = blocked().add(Hold(reason=label))
        ready = verdict(frozen.revision, 0, True)
        assert apply(frozen, FLAT, ready, START) == frozen
        assert not permissions(frozen, HELD).sell
        assert permissions(frozen, replace(HELD, orders=Orders.OWN)).cancel
