"""Check the unattended control rules over every reachable state and request."""

from collections import deque
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal
from itertools import permutations, product

import pytest
from pydantic import ValidationError

from signal_foundry.boundary import FoundryError, decode, encode
from signal_foundry.trading.control.mandate import Caps, Mandate
from signal_foundry.trading.control.state import (
    MAX_PAUSES,
    Facts,
    Hold,
    Holds,
    Market,
    Mode,
    Orders,
    Party,
    Permissions,
    Style,
    close,
    command,
    fault,
    limit,
    mode,
    permissions,
    recover,
    starting,
)
from signal_foundry.trading.market_time import Session

OWNER = Party(role="owner", name="owner")
A = Party(role="agent", name="agent-a")
B = Party(role="agent", name="agent-b")
SAFER = ("pause", "exit", "freeze")
FAULTS = ("restart", "data", "alerts", "host")
RANK = {Mode.RUNNING: 0, Mode.PAUSED: 1, Mode.EXIT_ONLY: 2, Mode.FROZEN: 3}
YES_NO = (False, True)
FACTS = [Facts(*v) for v in product(Market, YES_NO, YES_NO, Orders, YES_NO)]
GOOD = Facts(Market.OPEN, True, True, Orders.NONE, True)
CLOSED = replace(GOOD, market=Market.CLOSED)
UNSURE = replace(GOOD, market=Market.UNKNOWN)
CLEAR = Holds(schema_version="paper-holds-2", revision=0, active=())
HELD = replace(GOOD, flat=False)


def act(holds, facts, event):
    """Return the next holds. A refused request leaves them unchanged."""
    kind, *rest = event
    try:
        if kind == "command":
            return command(holds, facts, *rest, holds.revision)
        if kind == "fault":
            return fault(holds, *rest)
        if kind == "recover":
            return recover(holds, facts, *rest, holds.revision)
        if kind == "limit":
            return limit(holds, *rest)
        return close(holds, facts)
    except FoundryError as exc:
        assert exc.code == "control_refused"
        return holds


COMMANDS = [
    ("command", party, request)
    for party in (OWNER, A, B)
    for request in (*SAFER, "resume", "clear", "renew")
]
SYSTEM = [
    *(("fault", cause) for cause in FAULTS),
    *(("recover", cause) for cause in FAULTS),
    ("limit", "loss"),
    ("limit", "mandate"),
    ("limit", "untrusted"),
    ("close",),
]


def plain(holds):
    """Ignore the revision, which grows without bound, when comparing states."""
    return holds.model_copy(update={"revision": 0})


def reach(start, events, facts=FACTS):
    seen, queue = {plain(start)}, deque([plain(start)])
    while queue:
        holds = queue.popleft()
        for event in events:
            for fact in facts:
                after = plain(act(holds, fact, event))
                if after not in seen:
                    seen.add(after)
                    queue.append(after)
    return seen


@pytest.fixture(scope="module")
def reachable():
    # Refusals and closes depend only on these facts, so five cases cover them.
    cases = [
        GOOD,
        HELD,
        CLOSED,
        UNSURE,
        replace(GOOD, reconciled=False),
    ]
    return reach(starting(), COMMANDS + SYSTEM, cases)


def test_every_state_keeps_its_safety_rules(reachable):
    # Any subset of ten system reasons and three separate pauses.
    assert len(reachable) == 2**13
    for holds, facts in product(reachable, FACTS):
        current, may = mode(holds, facts), permissions(holds, facts)
        if may.buy:
            assert not holds.active and facts.market is Market.OPEN
            assert facts.settled and facts.mandate_current
        if current is Mode.OFF:
            assert facts.settled and facts.market is Market.CLOSED
        if (
            current is not Mode.FROZEN
            and facts.market is Market.OPEN
            and facts.reconciled
        ):
            # Only a freeze or an order already at work can delay selling shares.
            assert may.sell == (not facts.flat and facts.orders is Orders.NONE)
        if current is Mode.FROZEN:
            assert not may.buy and not may.sell
        assert may.cancel == (facts.orders is Orders.OWN)
        assert not (may.buy and may.sell)
        assert not (may.buy and current is not Mode.RUNNING)


def test_only_the_right_party_can_relax_a_state(reachable):
    for holds in reachable:
        for event in COMMANDS + SYSTEM:
            for facts in (GOOD, HELD, CLOSED, UNSURE):
                after = act(holds, facts, event)
                lost = set(holds.active) - set(after.active)
                if not lost:
                    continue
                assert not {hold.reason for hold in lost} & {"freeze", "untrusted"}
                if event[0] == "command":
                    assert mode(holds, facts) is not Mode.FROZEN
                if event[0] == "recover":
                    assert lost == {Hold(reason=event[1])}
                elif event[1].role == "agent":
                    assert event[2] == "resume"
                    assert lost == {Hold(reason="pause", party=event[1])}
                elif event[2] in ("clear", "renew"):
                    assert facts.settled and facts.market is Market.CLOSED
                    if event[2] == "renew":
                        assert lost == {Hold(reason="mandate")}
                    else:
                        assert Hold(reason="mandate") not in lost
                else:
                    assert {hold.reason for hold in lost} == {"pause"}


def test_safer_requests_commute_repeat_and_never_relax(reachable):
    requests = [("command", p, r) for p in (OWNER, A) for r in SAFER]
    requests += [("fault", "data"), ("limit", "loss"), ("limit", "untrusted")]
    for holds in reachable:
        for first in requests:
            once = act(holds, HELD, first)
            assert act(once, HELD, first).active == once.active
            assert RANK[mode(once, HELD)] >= RANK[mode(holds, HELD)]
            for second in requests[: requests.index(first)]:
                assert act(once, HELD, second) == act(
                    act(holds, HELD, second), HELD, first
                )


@pytest.mark.parametrize(
    "held",
    [
        Hold(reason="exit"),
        Hold(reason="loss"),
        Hold(reason="overnight"),
        Hold(reason="mandate"),
        Hold(reason="pause", party=A),
    ],
)
def test_nothing_else_ends_an_exit_loss_or_someone_elses_pause(held):
    # Regression: a restart once turned an exit into a pause, then buying resumed.
    events = SYSTEM + [("command", B, r) for r in (*SAFER, "resume", "clear", "renew")]
    for holds in reach(CLEAR.add(held), events, [GOOD, HELD]):
        assert held in holds.active
        assert not permissions(holds, GOOD).buy


def test_each_fault_waits_for_its_own_recovery():
    holds = fault(fault(CLEAR, "restart"), "data")
    fresh = recover(holds, GOOD, "data", holds.revision)
    assert mode(fresh, GOOD) is Mode.PAUSED  # The restart still needs its check.
    with pytest.raises(FoundryError, match="control_refused"):
        recover(fresh, replace(GOOD, reconciled=False), "restart", fresh.revision)
    assert mode(recover(fresh, GOOD, "restart", fresh.revision), GOOD) is Mode.RUNNING
    with pytest.raises(FoundryError, match="control_refused"):
        recover(limit(fresh, "loss"), GOOD, "loss", fresh.revision + 1)


def test_expired_mandate_stops_buying_and_still_sells():
    late = replace(HELD, mandate_current=False)
    assert mode(CLEAR, late) is Mode.EXIT_ONLY
    assert permissions(CLEAR, late).sell and not permissions(CLEAR, late).buy


def test_close_keeps_an_unproved_or_open_position_visible():
    assert close(CLEAR, CLOSED) == CLEAR
    assert mode(CLEAR, CLOSED) is Mode.OFF
    for change in (
        {"flat": False},
        {"reconciled": False},
        {"orders": Orders.OWN},
        {"orders": Orders.UNKNOWN},
    ):
        facts = replace(CLOSED, **change)
        holds = close(CLEAR, facts)
        assert holds.reasons == {"overnight"}
        assert mode(holds, facts) is Mode.EXIT_ONLY
        with pytest.raises(FoundryError, match="control_refused"):
            command(holds, facts, OWNER, "clear", holds.revision)
        assert not command(holds, CLOSED, OWNER, "clear", holds.revision).active


def test_too_many_pauses_merge_the_same_way_in_any_order():
    # Arrival order once decided whose pause survived.
    full = CLEAR
    for index in range(MAX_PAUSES - 1):
        party = Party(role="agent", name=f"agent-{index}")
        full = command(full, GOOD, party, "pause")
    first, second = (
        command(command(full, GOOD, one, "pause"), GOOD, two, "pause")
        for one, two in ((A, B), (B, A))
    )
    assert first == second and first.reasons == {"pauses"}
    later = command(first, GOOD, A, "pause")
    assert later.active == first.active and later.revision == first.revision + 1
    assert mode(later, GOOD) is Mode.PAUSED
    with pytest.raises(FoundryError, match="control_refused"):
        command(later, GOOD, A, "resume", later.revision)
    # Clearing a limit leaves it. Only the owner's resume lifts it.
    cleared = command(later, CLOSED, OWNER, "clear", later.revision)
    assert cleared.reasons == {"pauses"}
    assert not command(cleared, GOOD, OWNER, "resume", cleared.revision).active


def test_unknown_market_blocks_trading_and_owner_releases():
    # A clock timeout once counted as a proved close.
    holds = limit(limit(CLEAR, "loss"), "mandate")
    assert mode(CLEAR, UNSURE) is Mode.PAUSED
    for flat in YES_NO:
        may = permissions(CLEAR, replace(UNSURE, flat=flat))
        assert not may.buy and not may.sell
    for request in ("clear", "renew"):
        with pytest.raises(FoundryError, match="control_refused"):
            command(holds, UNSURE, OWNER, request, holds.revision)


def test_an_incomplete_record_never_reads_as_nothing_held():
    # An empty record once allowed purchases.
    complete = limit(CLEAR, "loss").wire()
    for missing in complete:
        with pytest.raises(ValidationError):
            Holds.model_validate({k: v for k, v in complete.items() if k != missing})
    assert not hasattr(Holds, "drop")


def test_holds_survive_the_journal_and_reject_tampering():
    holds = limit(command(starting(), GOOD, A, "pause"), "loss")
    assert Holds.model_validate(decode(encode(holds.wire()))) == holds
    pause = Hold(reason="pause", party=A)
    for bad in (
        {"active": [{"reason": "pause"}]},
        {"active": [{"reason": "loss", "party": A.wire()}]},
        {"active": [pause.wire(), pause.wire()]},
        {"active": [{"reason": "restart"}, {"reason": "data"}]},
        {"active": [{"reason": "unknown"}]},
        {"active": [], "mode": "running"},
        {
            "active": [
                Hold(reason="pause", party=Party(role="agent", name=f"a{i:02}")).wire()
                for i in range(MAX_PAUSES + 1)
            ]
        },
    ):
        with pytest.raises(ValidationError):
            Holds.model_validate({**CLEAR.wire(), **bad})


def test_unknown_requests_and_loose_facts_fail_closed():
    with pytest.raises(FoundryError, match="control_refused"):
        command(CLEAR, GOOD, OWNER, "raise-limit", 0)
    with pytest.raises(FoundryError, match="control_refused"):
        command(CLEAR, GOOD, A, "resume", 0)
    for change in ({"market": "open"}, {"orders": None}, {"flat": 1}):
        with pytest.raises(TypeError):
            replace(GOOD, **change)


def test_a_replayed_release_cannot_lift_a_newer_hold():
    # The same party or cause can hold twice.
    first = command(CLEAR, GOOD, A, "pause")
    again = command(first, GOOD, A, "pause")
    assert again.active == first.active
    for stale in (first.revision, None, True, str(again.revision)):
        with pytest.raises(FoundryError, match="control_refused"):
            command(again, GOOD, A, "resume", stale)
    lifted = command(again, GOOD, A, "resume", again.revision)
    later = command(lifted, GOOD, A, "pause")
    with pytest.raises(FoundryError, match="control_refused"):
        command(later, GOOD, A, "resume", again.revision)
    old = fault(CLEAR, "data")
    new = fault(old, "data")
    with pytest.raises(FoundryError, match="control_refused"):
        recover(new, GOOD, "data", old.revision)


def test_renewal_cannot_resume_buying_while_shares_are_held():
    # Buy, fill, expire, renew once returned to running.
    holds = limit(CLEAR, "mandate")
    assert mode(holds, HELD) is Mode.EXIT_ONLY and permissions(holds, HELD).sell
    for facts in (HELD, GOOD, replace(CLOSED, flat=False)):
        with pytest.raises(FoundryError, match="control_refused"):
            command(holds, facts, OWNER, "renew", holds.revision)
    with pytest.raises(FoundryError, match="control_refused"):
        expired = replace(CLOSED, mandate_current=False)
        command(holds, expired, OWNER, "renew", holds.revision)
    assert not command(holds, CLOSED, OWNER, "renew", holds.revision).active


def test_a_new_journal_cannot_buy_without_an_approval():
    fresh = recover(starting(), GOOD, "restart", 0)
    assert mode(fresh, GOOD) is Mode.EXIT_ONLY


def test_late_cuts_never_loosen_a_newer_one():
    # A late cut to 80 must not replace a cut to 60.
    def caps(notional, count, symbols):
        return Caps(
            maximum_order_notional=Decimal(notional),
            purchases_per_session=count,
            symbols=symbols,
        )

    start = mandate(symbols=["BBB", "AAA"]).caps
    cuts = [caps(80, 2, ("AAA",)), caps(60, 1, ("AAA", "BBB")), caps(70, 0, ("BBB",))]
    results = set()
    for order in permutations(cuts):
        now = start
        for cut in order:
            after = now.tighten(cut)
            assert after.maximum_order_notional <= now.maximum_order_notional
            assert set(after.symbols) <= set(now.symbols)
            now = after
        results.add(now)
    assert results == {caps(60, 0, ())}


def mandate(**changes):
    value = {
        "account": "a" * 64,
        "campaign": "b" * 64,
        "configurations": ["c" * 64],
        "symbols": ["AAA"],
        "sessions": ["2027-01-04", "2027-01-05"],
        "start_equity": "500",
        **changes,
    }
    return Mandate.model_validate(value)


@pytest.mark.parametrize(
    "changes",
    [
        {"total_loss_pct": "3.01"},
        {"daily_loss_pct": "2.6"},
        {"daily_loss_pct": "0"},
        {"sessions": []},
        {"sessions": [0]},
        {"sessions": [datetime(2027, 1, 4)]},
        {"sessions": ["2027-01-04T00:00:00"]},
        {"sessions": ["20270104"]},
        {"sessions": ["2027-W01-1"]},
        {"sessions": ["2027-1-04"]},
        {"sessions": ["2027-01-02"]},
        {"sessions": ["2027-01-05", "2027-01-04"]},
        {"sessions": ["2027-01-04", "2027-01-04"]},
        {"sessions": ["2027-01-04", "2027-02-04"]},
        {"sessions": [f"2027-01-{day:02}" for day in range(4, 10)]},
        {"symbols": ["AAA", "AAA"]},
        {"maximum_order_notional": "501"},
        {"maximum_position_notional": "501"},
        {"maximum_order_notional": "101"},
        {"exit_policy": {"attempts": 4}},
        {"exit_policy": {"attempts": 0}},
        {"exit_policy": {"request_budget": 17}},
        {"exit_policy": {"request_budget": 65}},
        {"exit_policy": {"concession_bps": 51}},
        {"exit_policy": {"lead_seconds": 14}},
        {"exit_policy": {"attempts": True}},
        {"environment": "alpaca-live"},
        {"purchases_per_session": 0},
        {"last_resort_market_exit": 1},
        {"start_equity": 500.0},
    ],
)
def test_mandate_rejects_wider_or_ambiguous_limits(changes):
    with pytest.raises(ValidationError):
        mandate(**changes)


def test_exit_policy_reserves_enough_for_every_attempt():
    widest = {"attempts": 4, "reserved_slots": 4, "request_budget": 23}
    assert mandate(exit_policy=widest).exit_policy.attempts == 4
    assert mandate(exit_policy={"request_budget": 18}).exit_policy.attempts == 3
    record = mandate()
    assert Mandate.model_validate(decode(encode(record.wire()))) == record


def test_caps_reject_repeated_symbols():
    with pytest.raises(ValidationError):
        Caps(
            maximum_order_notional=Decimal(1),
            purchases_per_session=1,
            symbols=("AAA", "AAA"),
        )


def test_mandate_admits_only_listed_exchange_sessions():
    def day(value):
        return Session(date=value, open="09:30", close="16:00")

    mandate().admit([day("2027-01-04"), day("2027-01-05")])
    with pytest.raises(FoundryError, match="mandate_calendar"):
        mandate().admit([day("2027-01-04")])


def test_loss_triggers_use_start_equity_and_the_high_water_mark():
    owner = mandate()

    def reached(equity, day="500", high="500"):
        return owner.loss_reached(
            equity=Decimal(equity), day_start=Decimal(day), high_water=Decimal(high)
        )

    assert not reached("495.01") and reached("495.00")  # 1% in one day
    assert not reached("487.51", day="487.60") and reached("487.50", day="487.60")
    # A gain given back within the day counts toward the total, not the day.
    assert not reached("500", high="506")
    assert reached("510", day="510", high="522.50")  # Gains do not widen the limit.
    assert mandate(total_loss_pct="3").total_loss_pct == 3
    assert owner.current(date(2027, 1, 5)) and not owner.current(date(2027, 1, 6))
    for bad in (
        ("NaN", "500", "500"),
        ("-1", "500", "500"),
        ("500", "500", "499"),
        ("506", "500", "505"),
    ):
        with pytest.raises(FoundryError, match="loss_inputs"):
            reached(*bad)


@pytest.mark.parametrize("text", ["0.00000001", "0.0000001", "0", "12.50"])
def test_a_tiny_cap_can_still_be_tightened(text):
    # Decimal wrote 1E-8, so a cut to a tiny cap failed.
    cap = Caps.model_validate(
        {"maximum_order_notional": text, "purchases_per_session": 1, "symbols": ()}
    )
    assert cap.tighten(cap) == cap


KEPT = replace(GOOD, style=Style.HELD, flat=False)
AFTER = replace(KEPT, market=Market.CLOSED)


def test_a_held_portfolio_can_buy_again_and_stays_overnight():
    assert permissions(CLEAR, KEPT) == Permissions(buy=True, sell=True, cancel=False)
    assert not permissions(CLEAR, replace(KEPT, style=Style.SESSION)).buy
    assert close(CLEAR, AFTER) == CLEAR
    assert close(CLEAR, replace(AFTER, style=Style.SESSION)).reasons == {"overnight"}


def test_an_ended_approval_stops_buying_but_does_not_sell_a_held_portfolio():
    ended = limit(CLEAR, "mandate")
    lapsed = replace(KEPT, mandate_current=False)
    for holds, facts in ((ended, KEPT), (CLEAR, lapsed), (ended, lapsed)):
        assert mode(holds, facts) is Mode.PAUSED
        assert not permissions(holds, facts).buy
        assert mode(holds, replace(facts, style=Style.SESSION)) is Mode.EXIT_ONLY
        # The loss limit and an exit request still sell everything.
        for cause in ("loss", "exit"):
            stop = holds.add(Hold(reason=cause))
            assert mode(stop, facts) is Mode.EXIT_ONLY
            assert permissions(stop, facts).sell and not permissions(stop, facts).buy


def test_a_held_portfolio_renews_with_shares_but_clears_a_loss_only_when_flat():
    ended = limit(CLEAR, "mandate")
    renewed = command(ended, AFTER, OWNER, "renew", ended.revision)
    assert not renewed.active
    for bad in ({"orders": Orders.UNKNOWN}, {"reconciled": False}):
        with pytest.raises(FoundryError):
            command(ended, replace(AFTER, **bad), OWNER, "renew", ended.revision)
    lost = limit(CLEAR, "loss")
    with pytest.raises(FoundryError):
        command(lost, AFTER, OWNER, "clear", lost.revision)
    assert not command(
        lost, replace(AFTER, flat=True), OWNER, "clear", lost.revision
    ).active


def test_an_unproved_held_close_blocks_buying_and_does_not_sell():
    for bad in ({"orders": Orders.OWN}, {"reconciled": False}):
        holds = close(CLEAR, replace(AFTER, **bad))
        assert holds.reasons == {"restart"} and mode(holds, KEPT) is Mode.PAUSED


def test_the_style_must_be_named_exactly():
    with pytest.raises(TypeError):
        replace(GOOD, style="held")


def test_only_a_held_mandate_may_use_the_fifteen_percent_ceiling():
    owner = mandate(style="held", total_loss_pct="15", daily_loss_pct="15")

    def reached(equity, day):
        return owner.loss_reached(
            equity=Decimal(equity), day_start=Decimal(day), high_water=Decimal(500)
        )

    assert not reached("425.01", "430") and reached("425.00", "430")
    assert mandate(style="held").total_loss_pct == Decimal("2.5")
    for changes in (
        {"style": "held", "total_loss_pct": "15.01"},
        {"total_loss_pct": "15"},
    ):
        with pytest.raises(ValidationError):
            mandate(**changes)


def test_every_held_case_only_differs_where_the_owner_agreed():
    reasons = ("restart", "data", "alerts", "host", "exit", "loss", "mandate")
    reasons += ("overnight", "freeze", "untrusted")
    for bits in product(YES_NO, repeat=len(reasons)):
        names = [name for name, on in zip(reasons, bits, strict=True) if on]
        active = tuple(Hold(reason=name) for name in sorted(names))
        holds = Holds(schema_version="paper-holds-2", revision=1, active=active)
        for facts in FACTS:
            held = replace(facts, style=Style.HELD)
            may, before = permissions(holds, held), permissions(holds, facts)
            assert (may.sell, may.cancel) == (before.sell, before.cancel)
            assert may.buy == (
                not active
                and facts.mandate_current
                and facts.reconciled
                and facts.orders is Orders.NONE
                and facts.market is Market.OPEN
            )
            if mode(holds, held) is not mode(holds, facts):
                ended = "mandate" in names or not facts.mandate_current
                assert ended and mode(holds, held) is Mode.PAUSED
                assert not {"exit", "loss", "overnight"} & set(names)


@pytest.mark.parametrize("market", [Market.OPEN, Market.UNKNOWN])
def test_a_close_without_proof_never_leaves_buying_allowed(market):
    for facts in (GOOD, KEPT):
        holds = close(CLEAR, replace(facts, market=market))
        assert holds.reasons == {"restart"} and not permissions(holds, facts).buy
