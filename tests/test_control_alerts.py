"""Check what the owner is told, and that a lost message is never hidden."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import combinations, product

import pytest
from pydantic import ValidationError

from signal_foundry.boundary import decode, encode
from signal_foundry.trading.control.alerts import (
    MAX_REPEATS,
    REPEAT_AFTER,
    WORDS,
    AlertLog,
    Outcome,
    Problem,
    check,
    due,
    note,
    problems,
    report,
    settle,
)
from signal_foundry.trading.control.state import (
    Facts,
    Hold,
    Holds,
    Market,
    Mode,
    Orders,
    Style,
    mode,
    permissions,
)

DAY = date(2027, 1, 5)
NOON = datetime(2027, 1, 5, 17, tzinfo=UTC)
ACCEPTED, NOT_DUE, FAILED = Outcome
QUIET = {
    "trader_silent": False,
    "on_battery": False,
    "woke": False,
    "exit_late": False,
}
GOOD = Facts(Market.OPEN, True, True, Orders.NONE, True)
SHUT = replace(GOOD, market=Market.CLOSED)
OWNS = replace(GOOD, flat=False, style=Style.HELD)
UNSURE = replace(GOOD, market=Market.UNKNOWN)
EVERY = list(product(Market, (False, True), (False, True), Orders, (False, True)))
CLEAR = Holds(schema_version="paper-holds-2", revision=0, active=())


def held(*reasons):
    holds = CLEAR
    for reason in reasons:
        holds = holds.add(Hold(reason=reason))
    return holds


class Phone:
    def __init__(self, broken=False):
        self.broken, self.texts = broken, []

    def send(self, text):
        if self.broken:
            raise ConnectionError("+1 555 0100 unreachable")
        self.texts.append(text)


@pytest.mark.parametrize(
    ("holds", "facts", "signals", "expected"),
    [
        (CLEAR, GOOD, {}, ()),
        (held("freeze"), GOOD, {}, (Problem.FROZEN,)),
        (held("untrusted"), GOOD, {}, (Problem.FROZEN,)),
        (CLEAR, replace(GOOD, orders=Orders.UNKNOWN), {}, (Problem.ORDER,)),
        (CLEAR, replace(GOOD, orders=Orders.OWN), {}, ()),
        (CLEAR, GOOD, {"exit_late": True}, (Problem.LATE,)),
        (CLEAR, GOOD, {"trader_silent": True}, (Problem.TRADER_SILENT,)),
        (CLEAR, replace(SHUT, flat=False), {}, (Problem.HELD,)),
        (CLEAR, replace(SHUT, reconciled=False), {}, (Problem.HELD,)),
        (CLEAR, replace(SHUT, orders=Orders.OWN), {}, (Problem.HELD,)),
        (CLEAR, replace(OWNS, market=Market.CLOSED), {}, ()),
        (CLEAR, replace(SHUT, style=Style.HELD), {}, ()),
        (
            CLEAR,
            replace(OWNS, market=Market.CLOSED, reconciled=False),
            {},
            (Problem.UNCONFIRMED,),
        ),
        (
            CLEAR,
            replace(OWNS, market=Market.CLOSED, orders=Orders.OWN),
            {},
            (Problem.UNCONFIRMED,),
        ),
        (CLEAR, replace(GOOD, flat=False), {}, ()),
        (held("loss"), GOOD, {}, (Problem.LOSS,)),
        (CLEAR, GOOD, {"woke": True}, (Problem.WOKE,)),
        (CLEAR, GOOD, {"on_battery": True}, (Problem.BATTERY,)),
        (CLEAR, SHUT, {"on_battery": True}, ()),
        (CLEAR, UNSURE, {"on_battery": True}, (Problem.BATTERY,)),
        (
            held("loss", "freeze"),
            replace(SHUT, orders=Orders.UNKNOWN),
            {"trader_silent": True, "woke": True, "exit_late": True},
            tuple(
                problem
                for problem in Problem
                if problem not in (Problem.UNCONFIRMED, Problem.BATTERY)
            ),
        ),
    ],
)
def test_each_problem_is_found(holds, facts, signals, expected):
    assert problems(holds, facts, **{**QUIET, **signals}) == expected


def test_no_message_claims_a_sale_is_happening():
    # "selling" was sent while everything was frozen.
    assert not any("selling what" in text for text in WORDS.values())


def test_every_problem_has_words_without_figures():
    assert set(WORDS) == set(Problem)
    assert not any(
        char.isdigit() or char == "$" for text in WORDS.values() for char in text
    )


def test_new_problem_sends_at_once_and_repeats_are_spaced_and_limited():
    phone, log = Phone(), AlertLog(day=DAY)
    log, sent = report(log, (Problem.LOSS,), NOON, phone)
    assert sent is ACCEPTED and len(phone.texts) == 1 and log.repeats == 0
    early = NOON + REPEAT_AFTER - timedelta(seconds=1)
    assert report(log, (Problem.LOSS,), early, phone) == (log, NOT_DUE)
    assert len(phone.texts) == 1
    # A different problem does not wait for the spacing or use up a repeat.
    log, _ = report(log, (Problem.BATTERY, Problem.LOSS), early, phone)
    assert len(phone.texts) == 2 and log.repeats == 0
    assert phone.texts[1].index(WORDS[Problem.LOSS]) < phone.texts[1].index(
        WORDS[Problem.BATTERY]
    )
    now = early
    for _ in range(MAX_REPEATS + 5):
        now += REPEAT_AFTER
        log, _ = report(log, (Problem.LOSS,), now, phone)
    assert log.repeats == MAX_REPEATS and len(phone.texts) == 2 + MAX_REPEATS
    # Something new still gets through after the limit.
    log, _ = report(log, (Problem.FROZEN,), now, phone)
    assert WORDS[Problem.FROZEN] in phone.texts[-1]


def test_nothing_is_sent_when_nothing_is_wrong():
    phone, log = Phone(), AlertLog(day=DAY)
    assert report(log, (), NOON, phone) == (log, NOT_DUE)
    log, _ = report(log, (Problem.LOSS,), NOON, phone)
    assert not due(log, (), NOON + REPEAT_AFTER)


def test_failed_message_is_reported_and_tried_again():
    log = AlertLog(day=DAY)
    assert report(log, (Problem.LOSS,), NOON, Phone(broken=True)) == (log, FAILED)
    assert note(log, "open", CLEAR, SHUT, NOON, Phone(broken=True)) == (log, FAILED)
    assert due(log, (Problem.LOSS,), NOON + timedelta(seconds=1))


def test_new_day_resets_but_a_clock_moved_back_does_not():
    log, _ = report(AlertLog(day=DAY), (Problem.LOSS,), NOON, Phone())
    log = log.model_copy(update={"repeats": MAX_REPEATS})
    assert not due(log, (Problem.LOSS,), NOON - timedelta(days=1))
    assert due(log, (Problem.LOSS,), NOON + timedelta(days=1))
    # 03:00 UTC is still the same evening in New York.
    assert not due(log, (Problem.LOSS,), datetime(2027, 1, 6, 3, tzinfo=UTC))


def test_morning_note_says_ready_only_when_buying_would_be_allowed():
    kinds = (
        "restart",
        "data",
        "host",
        "exit",
        "loss",
        "freeze",
        "untrusted",
        "mandate",
    )
    choices = [pick for size in range(3) for pick in combinations(kinds, size)]
    for reasons, values in product(choices, EVERY):
        facts, phone = Facts(*values), Phone()
        note(AlertLog(day=DAY), "open", held(*reasons), facts, NOON, phone)
        ready = "Ready for today" in phone.texts[0]
        opened = replace(facts, market=Market.OPEN)
        running = mode(held(*reasons), opened) is Mode.RUNNING
        known = facts.market is not Market.UNKNOWN
        assert ready == (running and facts.settled and known), (reasons, facts)
        assert all(reason in phone.texts[0] for reason in reasons)


def test_morning_note_ignores_the_alert_hold_it_is_about_to_test():
    phone = Phone()
    note(AlertLog(day=DAY), "open", held("alerts"), SHUT, NOON, phone)
    assert "Ready for today" in phone.texts[0]


def test_notes_are_sent_once_each_day():
    phone, log = Phone(), AlertLog(day=DAY)
    for when, expected in zip(
        ("open", "open", "close", "close"),
        (ACCEPTED, NOT_DUE, ACCEPTED, NOT_DUE),
        strict=True,
    ):
        log, sent = note(log, when, CLEAR, SHUT, NOON, phone)
        assert sent is expected
    assert len(phone.texts) == 2 and log.notes == ("open", "close")
    log, _ = note(log, "open", CLEAR, SHUT, NOON + timedelta(days=1), phone)
    assert len(phone.texts) == 3 and log.notes == ("open",)


def test_evening_note_never_claims_flat_without_proof():
    for values in EVERY:
        facts, phone = Facts(*values), Phone()
        note(AlertLog(day=DAY), "close", CLEAR, facts, NOON, phone, ("AAPL", "MSFT"))
        text = phone.texts[0]
        assert ("No shares held" in text) == facts.settled
        assert ("AAPL, MSFT" in text) != facts.settled
        phone = Phone()
        note(AlertLog(day=DAY), "close", CLEAR, facts, NOON, phone)
        assert ("not confirmed flat. Check your broker" in phone.texts[0]) != (
            facts.settled
        )


def test_history_survives_a_restart_and_refuses_damage():
    log, _ = report(AlertLog(day=DAY), (Problem.LOSS,), NOON, Phone())
    assert AlertLog.model_validate(decode(encode(log.model_dump(mode="json")))) == log
    for bad in (
        {"reported": (Problem.LOSS, Problem.LOSS), "last": NOON},
        {"reported": (Problem.LOSS,)},
        {"last": NOON},
        {"notes": ("open", "open")},
        {"repeats": 1},
        {"ongoing": (Problem.LOSS,)},
        {"reported": (Problem.LOSS,), "last": NOON, "ongoing": (Problem.LOSS,) * 2},
        {"reported": (Problem.LOSS,), "last": NOON, "repeats": MAX_REPEATS + 1},
    ):
        with pytest.raises(ValidationError):
            AlertLog(day=DAY, **bad)


def test_times_need_a_timezone():
    with pytest.raises(ValueError, match="timezone"):
        report(AlertLog(day=DAY), (), datetime(2027, 1, 5, 12), Phone())


def test_a_clock_moved_back_cannot_repeat_early():
    # Moving back 16 minutes once allowed a repeat.
    log, _ = report(AlertLog(day=DAY), (Problem.LOSS,), NOON, Phone())
    earlier = NOON - REPEAT_AFTER - timedelta(minutes=1)
    assert not due(log, (Problem.LOSS,), earlier)
    log, sent = report(log, (Problem.FROZEN,), earlier, Phone())
    assert sent is ACCEPTED and log.last == NOON


def test_only_a_later_accepted_message_lifts_the_alert_hold():
    # "nothing to send" once looked like success.
    blocked = settle(CLEAR, GOOD, FAILED, 0)
    assert blocked.reasons == {"alerts"}
    now = blocked.revision
    assert settle(blocked, GOOD, NOT_DUE, now) == blocked
    assert settle(blocked, GOOD, ACCEPTED, now - 1) == blocked
    assert not settle(blocked, GOOD, ACCEPTED, now).active
    assert settle(CLEAR, GOOD, ACCEPTED, 0) == CLEAR
    frozen = held("alerts", "freeze")
    assert settle(frozen, GOOD, ACCEPTED, frozen.revision) == frozen


def test_a_test_message_can_prove_recovery():
    phone = Phone()
    assert check(phone) is ACCEPTED and len(phone.texts) == 1
    assert check(Phone(broken=True)) is FAILED


def test_outside_text_never_reaches_a_message():
    # A fake multi-line symbol was sent as written.
    for bad in (("AAPL\nCall this number",), ("aapl",), ["AAPL"], ("A",) * 6):
        phone = Phone()
        facts = replace(SHUT, flat=False)
        note(AlertLog(day=DAY), "close", CLEAR, facts, NOON, phone, bad)
        assert "Last known" not in phone.texts[0]
        assert "Check your broker" in phone.texts[0]
    with pytest.raises(ValueError, match="note"):
        note(AlertLog(day=DAY), "noon", CLEAR, SHUT, NOON, Phone())


def test_a_problem_that_returns_is_sent_at_once_within_the_daily_limit():
    # A second unplug once waited 15 minutes.
    phone, log, battery = Phone(), AlertLog(day=DAY), (Problem.BATTERY,)
    minute, sent = timedelta(minutes=1), []
    for step in range(60):
        active = battery if step % 2 == 0 else ()
        log, outcome = report(log, active, NOON + step * minute, phone)
        log = AlertLog.model_validate(decode(encode(log.wire())))
        if outcome is ACCEPTED:
            sent.append(step)
    assert sent == [2 * index for index in range(MAX_REPEATS + 1)]


def test_a_failed_message_about_a_returned_problem_is_tried_again():
    log, _ = report(AlertLog(day=DAY), (Problem.LOSS,), NOON, Phone())
    log, _ = report(log, (), NOON, Phone())
    log, outcome = report(log, (Problem.LOSS,), NOON, Phone(broken=True))
    assert outcome is FAILED
    assert report(log, (Problem.LOSS,), NOON, Phone())[1] is ACCEPTED


def test_no_message_offers_a_grace_period_or_a_forced_sale():
    text = " ".join(WORDS.values()).lower()
    assert "five minutes" not in text and "exit will be requested" not in text


def test_a_held_portfolio_is_not_reported_as_a_fault():
    # The morning note said it would not buy when it would.
    phone = Phone()
    log, _ = note(AlertLog(day=DAY), "open", CLEAR, OWNS, NOON, phone)
    assert permissions(CLEAR, OWNS).buy and "Ready for today" in phone.texts[-1]
    shut = replace(OWNS, market=Market.CLOSED)
    note(log, "close", CLEAR, shut, NOON, phone, ("AAA", "BBB"))
    assert "Holding shares overnight, as approved" in phone.texts[-1]
    assert "Held: AAA, BBB. No orders working." in phone.texts[-1]
    note(log, "close", CLEAR, shut, NOON, phone, ("+1 555 0100",))
    assert "555" not in phone.texts[-1] and "No orders working" in phone.texts[-1]
    note(log, "close", CLEAR, replace(shut, flat=True), NOON, phone)
    assert "No shares held" in phone.texts[-1]


@pytest.mark.parametrize("change", [{"reconciled": False}, {"orders": Orders.OWN}])
def test_a_held_portfolio_that_is_not_confirmed_says_so(change):
    phone, facts = Phone(), replace(OWNS, **change)
    note(AlertLog(day=DAY), "open", CLEAR, facts, NOON, phone)
    assert "It will not buy. Reasons: account not confirmed." in phone.texts[-1]
    shut = replace(facts, market=Market.CLOSED)
    note(AlertLog(day=DAY), "close", CLEAR, shut, NOON, phone, ("AAA",))
    assert "account is not confirmed. Last known shares: AAA" in phone.texts[-1]
