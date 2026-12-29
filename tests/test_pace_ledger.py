"""Reconstruct every debit, clock limit and interrupted trip independently."""

from decimal import Decimal

import numpy as np
import pytest
from pydantic import ValidationError

from signal_foundry.trading.pace.ledger import (
    Cash,
    SessionBook,
    Signal,
    Strategy,
    Ticket,
    price_trip,
)
from signal_foundry.trading.pace.simulate import session

SYMBOLS = ("AAA", "BBB", "CCC")


def signal(t=65, **fields):
    values = dict(
        symbol="AAA",
        minute=t,
        hold=5,
        close=90,
        dip=-2.0,
        bounce=False,
        prediction=None,
    )
    return Signal.model_validate({**values, **fields})


def price(buy=90, sell=91, low=89):
    return Ticket(
        signal=signal(), buy=buy, sell=sell, low=low, status="closed", net=0.819
    )


def test_order_spacing_exact_fees_and_next_day_cash():
    # We can buy five $90 shares with $500. The sixth needs a settled sale.
    day = np.full((3, 390, 5), 90.0)
    candidates = [signal(t) for t in range(65, 365)]
    for i in range(65, 365, 7):
        day[0, i + 6, 0] = 91
    cash = Cash("settled")
    d = session(cash, candidates, SYMBOLS, day)
    assert [o.signal.minute for o in d.orders] == [65, 72, 79, 86, 93]
    assert d.net == 4.095 and d.rejected == 300 - 5 * 7
    assert cash.available == Decimal("49.55") and cash.prior == Decimal("4.095")
    s = session(cash, candidates[:1], SYMBOLS, day)
    assert s.net == 0.819 and cash.available == Decimal("414.005")
    Strategy(rule="fast", account="settled", sessions=(d, s))
    reuse = Cash("immediate")
    first = session(reuse, candidates, SYMBOLS, day)
    assert len(first.orders) == 43 and first.net == 35.217
    assert reuse.available == Decimal("535.217")
    second = session(reuse, candidates, SYMBOLS, day)
    assert len(second.orders) == 2 and second.rejected == 0
    third = session(reuse, candidates, SYMBOLS, day)
    assert not third.orders and third.net == 0
    Strategy(rule="fast", account="immediate", sessions=(first, second, third))
    with pytest.raises(ValueError, match="excess"):
        reuse.post(price())
    with pytest.raises(ValueError, match="unavailable"):
        Cash("settled", available=Decimal(90)).post(price())
    with pytest.raises(ValueError, match="disagree"):
        Cash("settled").post(price(sell=92))
    with pytest.raises(ValueError, match="excess"):
        cash.post(price())


@pytest.mark.parametrize(
    ("t", "i", "value", "status"),
    [
        (66, 0, np.nan, "gap"),
        (67, 2, np.nan, "gap"),
        (71, 0, np.nan, "gap"),
        (66, 0, 101, "entry_limit"),
        (71, 0, 101, "exit_limit"),
        (68, 2, 64, "loss_limit"),
    ],
)
def test_stop_on_first_failed_fill(t, i, value, status):
    day = np.full((3, 390, 5), 90.0)
    day[0, t, i] = value
    candidates = [signal(), signal(80)]
    book = Cash("settled")
    failed = session(book, candidates, SYMBOLS, day)
    assert failed.net is None and len(failed.orders) == 1
    assert failed.orders[0].status == status and book.failed
    later = session(book, candidates, SYMBOLS, day)
    assert later.net is None and not later.orders
    Strategy(rule="fast", account="settled", sessions=(failed, later))


def test_low_watermark_allows_no_profit_cushion_at_exact_limit():
    zero = Decimal(0)
    for prior in [zero, Decimal(55)]:
        assert price_trip(prior, 90, 91, 65.09) == ("loss_limit", None)
        assert price_trip(prior, 90, 91, 65.0901) == ("closed", Decimal(".819"))
    assert price_trip(Decimal(-10), 90, 91, 75.09) == ("loss_limit", None)
    for prices in [(None, 92, None), (101, None, 88), (90, 91, None), (91, 89, 90)]:
        with pytest.raises(ValueError):
            price_trip(zero, *prices)


@pytest.mark.parametrize(
    ("rule", "params"),
    [
        ("cash", {}),
        ("slow", {"minute": 66}),
        ("coarse", {"minute": 66, "prediction": 55}),
        ("bounce", {}),
        ("screened", {"prediction": 32}),
        ("fast", {"bounce": True}),
        ("fast", {"hold": 15}),
        ("fast", {"dip": 0}),
        ("slow", {"prediction": 21}),
        ("time", {}),
        ("phase", {"prediction": 30}),
    ],
)
def test_signal_rejects_impossible_decisions(rule, params):
    signal_params = signal().wire() | params
    with pytest.raises(ValueError):
        Signal.model_validate(signal_params).validate_rule(rule)


def test_never_publish_unsupported_cash_or_balances():
    example = SessionBook(orders=(price(),), net=0.819, rejected=0)
    for params in [dict(net=0), dict(rejected=1), dict(rejected=300)]:
        with pytest.raises(ValidationError):
            Strategy(
                rule="fast", account="settled", sessions=(example.wire() | params,)
            )
    for mode, rule in [("settled", "cash"), ("immediate", "fast")]:
        with pytest.raises(ValidationError):
            Strategy(
                rule=rule, account=mode, sessions=(dict(orders=[], net=0, rejected=2),)
            )


@pytest.mark.parametrize("account", ["settled", "immediate"])
def test_yesterdays_gain_cannot_cover_a_session_stop(account):
    marks = np.full((3, 390, 5), 50.0)
    marks[0, 71, 0] = 90
    book = Cash(account)
    first = session(book, [signal()], SYMBOLS, marks)
    assert first.net == 39.86
    marks[:] = 80
    marks[0, [71, 78], 0] = 65
    second = session(book, [signal(), signal(72), signal(79)], SYMBOLS, marks)
    assert second.net is None and book.failed
    assert [o.status for o in second.orders] == ["closed", "loss_limit"]
    assert second.orders[0].net == -15.145
    assert book.prior == Decimal("24.715") and book.loss_base == Decimal("-15.145")
    Strategy(account=account, rule="fast", sessions=(first, second))
    forged = second.wire()
    forged["orders"][1].update(status="closed", net=-15.145)
    forged["net"] = -30.29
    with pytest.raises(ValidationError, match="cash flow"):
        Strategy(account=account, rule="fast", sessions=(first, forged))


def test_cap_only_counts_completed_round_trips():
    from foundry_build.pace_reference import totals

    day = np.full((3, 390, 5), 10.0)
    candidates = [signal(t) for t in range(65, 365)]
    cash = Cash("settled")
    first = session(cash, candidates, SYMBOLS, day)
    day[0, 73, 0] = np.nan
    second = session(cash, candidates, SYMBOLS, day)
    assert cash.trips == 44 and len(first.orders) + len(second.orders) == 45
    book = Strategy(rule="fast", account="settled", sessions=(first, second))
    summary = totals([book])
    assert summary["statuses"] == {"closed": 44, "gap": 1}
    assert summary["capped"] == 0 and "net" not in summary
