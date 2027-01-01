"""The simulated put account, with an invented market and invented weeks."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from signal_foundry import cli
from signal_foundry.boundary import FoundryError
from signal_foundry.trading import put_book
from signal_foundry.trading.crypto_feed import NotReady
from signal_foundry.trading.put_book import (
    TOO_LATE,
    Account,
    Book,
    Damaged,
    deadline,
    friday_before,
    status,
    step,
)
from signal_foundry.trading.put_example import Invented, example
from signal_foundry.trading.put_market import Quote, Unusable, listed
from signal_foundry.trading.put_rule import Put

FRIDAY = date(2030, 1, 4)
SATURDAY = datetime(2030, 1, 5, 3, 45, tzinfo=UTC)
WEEK = timedelta(days=7)
NIGHT = timedelta(days=1)
SECOND = timedelta(seconds=1)
NEXT = SATURDAY + WEEK
Change = Callable[[Quote], Quote]


class Market(Invented):
    """The example's market, with faults and delays that a test can switch on."""

    def __init__(self, *prices: float) -> None:
        spots = {FRIDAY + WEEK * n: p for n, p in enumerate(prices or (50_000.0,) * 6)}
        super().__init__(spots)
        self.change: Change = lambda quote: quote
        self.settled = True
        self.only: list[Put] | None = None
        self.slow = timedelta(0)

    def puts(self, expiry: datetime) -> list[Put]:
        return super().puts(expiry) if self.only is None else self.only

    def quote(self, name: str) -> Quote:
        self.now += self.slow
        return self.change(super().quote(name))

    def delivery(self, day: date) -> float | None:
        return super().delivery(day) if self.settled else None


def rising(_last: date, count: int) -> list[float]:
    return [100.0] * (count - 1) + [101.0]


def falling(_last: date, count: int) -> list[float]:
    return [100.0] * (count - 1) + [99.0]


@pytest.fixture
def book(tmp_path: Path) -> Book:
    return Book(tmp_path.resolve() / "book", create=True)


def go(book: Book, market: Market, now: datetime, closes=rising) -> list[str]:  # type: ignore[no-untyped-def]
    market.now = now
    return step(book, market, closes, lambda: market.now)


def test_sale_held_to_its_own_delivery(book: Book) -> None:
    market = Market(50_000, 40_000)
    assert go(book, market, SATURDAY) == ["sold one week's put"]
    sold = book.account()
    assert sold.sale is not None
    sale = sold.sale
    assert sale.quantity == 0.02
    assert sold.cash == pytest.approx(1000 + sale.income)
    assert sold.equity < sold.cash  # The obligation counts from the first moment.
    for n in range(1, 7):  # Nothing is replaced or credited again in the week.
        assert go(book, market, SATURDAY + NIGHT * n) == []
        assert book.account().cash == sold.cash
        assert book.account().sale == sale
        assert book.account().valued > sold.valued
    assert go(book, market, NEXT, falling) == [
        "a contract settled",
        "Bitcoin is not rising, so cash this week",
    ]
    after = book.account()
    owed = 0.02 * (sale.put.strike - 40_000 + 0.00015 * 40_000)
    assert after.cash == pytest.approx(sold.cash - owed)
    assert (after.sale, after.sales, after.paid_out) == (None, 1, 1)
    assert after.equity == after.cash


def test_worthless_delivery_costs_nothing(book: Book) -> None:
    market = Market(50_000, 50_000)
    go(book, market, SATURDAY)
    cash = book.account().cash
    go(book, market, NEXT, falling)
    assert (book.account().cash, book.account().paid_out) == (cash, 0)


def test_missing_delivery_price_keeps_the_obligation(book: Book) -> None:
    market = Market(50_000, 40_000)
    go(book, market, SATURDAY)
    before = book.account()
    market.settled = False
    for n in range(3):
        said = go(book, market, NEXT + NIGHT * n)
        assert said == ["waiting for the official delivery price"]
    assert book.account() == before
    market.settled = True
    assert go(book, market, NEXT + NIGHT * 3) == [
        "a contract settled",
        "no sale in time, so a missed week is cash",
    ]
    assert book.account().cash < before.cash
    assert book.account().sale is None


def test_a_loss_shows_even_if_the_next_sale_fails(book: Book) -> None:
    market = Market(50_000, 40_000)
    go(book, market, SATURDAY)

    def stop(quote: Quote) -> Quote:
        raise Unusable("stopped")

    market.change = stop
    with pytest.raises(Unusable):
        go(book, market, NEXT)  # It settles, and then stops before the next sale.
    halfway = book.account()
    assert (halfway.sale, halfway.paid_out, halfway.sales) == (None, 1, 1)
    assert halfway.equity == halfway.cash < 900
    assert halfway.valued == halfway.made == NEXT
    market.change = lambda quote: quote
    assert go(book, market, NEXT + timedelta(minutes=5)) == ["sold one week's put"]
    assert (book.account().paid_out, book.account().sales) == (1, 2)


def test_a_repeated_moment_is_refused(book: Book) -> None:
    market = Market()
    go(book, market, SATURDAY)
    before = book.account()
    for now in (SATURDAY, SATURDAY - NIGHT):
        with pytest.raises(FoundryError) as caught:
            go(book, market, now)
        assert caught.value.code == "put_book_clock"
    assert book.account() == before


def test_a_clock_that_turns_back_or_has_no_zone(book: Book) -> None:
    times = iter([SATURDAY, SATURDAY - SECOND])
    with pytest.raises(FoundryError) as caught:
        step(book, Market(), rising, lambda: next(times))
    assert caught.value.code == "put_book_clock"
    for zone in (None, timezone(timedelta(hours=1))):
        with pytest.raises(ValueError, match="UTC"):
            step(book, Market(), rising, lambda z=zone: datetime(2030, 2, 1, tzinfo=z))


def test_each_reading_is_compared_with_the_one_before(book: Book) -> None:
    last = deadline(FRIDAY)
    times = iter([last - 2 * SECOND, last - SECOND, last + 10 * SECOND, last])
    market = Market()
    market.now = last - 2 * SECOND
    with pytest.raises(FoundryError) as caught:
        step(book, market, rising, lambda: next(times))
    assert caught.value.code == "put_book_clock"
    assert book.account().sale is None


@pytest.mark.parametrize("settles", [False, True])
def test_the_window_includes_both_ends(book: Book, settles: bool) -> None:
    market = Market()
    due = FRIDAY
    if settles:
        go(book, market, SATURDAY)
        due += WEEK
    opening = deadline(due) - put_book.WINDOW
    go(book, market, opening - timedelta(microseconds=1))
    assert book.account().sale is None and book.account().due == due
    assert "sold one week's put" in go(book, market, deadline(due))
    assert book.account().made == deadline(due)


@pytest.mark.parametrize("jump", [WEEK * 62, timedelta(hours=2)])
def test_a_wrong_clock_cannot_settle_anything(book: Book, jump: timedelta) -> None:
    market = Market(*(40_000.0,) * 70)
    go(book, market, SATURDAY)
    before = book.account()
    times = iter([SATURDAY + WEEK * 62] if jump > WEEK else [NEXT, NEXT + jump])
    with pytest.raises(FoundryError) as caught:
        step(book, market, rising, lambda: next(times))
    assert caught.value.code == "put_book_clock"
    assert book.account() == before
    assert "a contract settled" in go(book, market, NEXT)


def test_a_mark_from_before_the_sale_is_not_used(book: Book) -> None:
    market = Market()
    go(book, market, SATURDAY)
    before = book.account()
    for quoted, now in ((-60, 1), (-1, 60)):
        at = SATURDAY + quoted * SECOND
        market.change = lambda q, at=at: replace(q, at=at, mark=49_000.0)
        assert go(book, market, SATURDAY + now * SECOND) == [
            "the quote is not fresh, so no value today"
        ]
    assert book.account() == before
    market.change = lambda q: q
    go(book, market, SATURDAY + 90 * SECOND)
    late = (SATURDAY + 80 * SECOND).isoformat()
    with pytest.raises(Damaged) as caught:
        made = SATURDAY + 100 * SECOND
        book.add(book.account(), made, "value", {"mark": 1.0, "quoted": late})
    assert "already used" in caught.value.detail


def test_a_read_during_another_step(
    book: Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    market = Market()
    go(book, market, SATURDAY)
    before, load = book.account(), Book._load
    once = iter([True])

    class Interrupted:
        """Lets another step add a record between two reads of one snapshot."""

        def __init__(self, db: sqlite3.Connection) -> None:
            self.db = db

        def execute(self, text: str) -> sqlite3.Cursor:
            if text.startswith("SELECT") and next(once, False):
                edit(book, "PRAGMA user_version = 9")
            return self.db.execute(text)

    edit(book, "PRAGMA journal_mode = WAL")
    monkeypatch.setattr(
        Book, "_load", lambda self, db: load(self, Interrupted(db))  # type: ignore[arg-type]
    )
    assert book.account() == before
    with pytest.raises(Damaged):  # The change is there, in the next snapshot.
        book.account()


def test_one_step_at_a_time(book: Book) -> None:
    with book.alone():
        with pytest.raises(FoundryError) as caught, book.alone():
            raise AssertionError("two steps")
        assert caught.value.code == "put_book_busy"
    with book.alone():
        pass


def test_a_gap_of_years_is_taken_for_a_wrong_clock(book: Book) -> None:
    go(book, Market(), SATURDAY, falling)
    before = book.account()
    with pytest.raises(FoundryError) as caught:
        go(book, Market(), SATURDAY + timedelta(days=367))
    assert caught.value.code == "put_book_clock"
    assert book.account() == before


def test_two_steps_at_once(book: Book) -> None:
    market = Market()
    stale = book.start(SATURDAY - NIGHT)
    go(book, market, SATURDAY)
    with pytest.raises(FoundryError) as caught:
        book.add(stale, NEXT, "cash", {"friday": str(FRIDAY), "why": "not rising"})
    assert caught.value.code == "put_book_busy"


@pytest.mark.parametrize(
    "change",
    [
        lambda q: replace(q, bid=None),
        lambda q: replace(q, size=0.01),
        lambda q: replace(q, spot=30_000.0),
        lambda q: replace(q, at=q.at - timedelta(minutes=3)),
        lambda q: replace(q, at=q.at + SECOND),
        lambda q: replace(q, name=q.name.replace("000-P", "500-P")),
    ],
)
def test_no_sale_without_a_usable_bid(book: Book, change: Change) -> None:
    market = Market()
    market.change = change
    (said,) = go(book, market, SATURDAY)
    assert said.endswith("no sale yet")
    assert book.account().sale is None
    market.change = lambda quote: quote
    assert go(book, market, SATURDAY + NIGHT) == ["sold one week's put"]


MS = timedelta(milliseconds=1)


@pytest.mark.parametrize(
    ("after", "strike"), [(-MS, 48_000), (0 * MS, 48_000), (MS, 45_000), (None, 45_000)]
)
def test_only_contracts_that_were_listed_by_then(
    book: Book, after: timedelta | None, strike: int
) -> None:
    near, far = (listed(f"BTC_USDC-11JAN30-{k}-P") for k in (48_000, 45_000))
    created = None if after is None else SATURDAY + after
    market = Market()
    market.only = [
        replace(near, created=created),
        replace(far, created=SATURDAY - NIGHT),
    ]
    assert go(book, market, SATURDAY) == ["sold one week's put"]
    sale = book.account().sale
    assert sale is not None and sale.put.strike == strike


@pytest.mark.parametrize(
    ("before", "sells"), [(MS, False), (0 * MS, True), (-MS, True)]
)
def test_a_quote_cannot_be_older_than_its_listing(
    book: Book, before: timedelta, sells: bool
) -> None:
    created = SATURDAY - SECOND
    market = Market()
    market.only = [replace(listed("BTC_USDC-11JAN30-48000-P"), created=created)]
    market.change = lambda quote: replace(quote, at=created - before)
    go(book, market, SATURDAY)
    assert (book.account().sale is not None) is sells


def test_an_answer_after_the_deadline_is_no_sale(book: Book) -> None:
    market = Market()
    last = deadline(FRIDAY)
    market.slow = 2 * SECOND
    assert go(book, market, last - SECOND) == ["the answers came too late, so no sale"]
    assert book.account().sale is None
    assert go(book, market, last + SECOND * 5) == [
        "no sale in time, so a missed week is cash"
    ]


def test_a_sale_carries_the_time_of_its_answer(book: Book) -> None:
    market = Market()
    market.slow = 30 * SECOND
    go(book, market, SATURDAY)
    assert book.account().made == SATURDAY + 30 * SECOND


def test_every_missed_week_is_recorded_as_cash(book: Book) -> None:
    market = Market()
    market.only = []
    assert go(book, market, SATURDAY) == [
        "no fitting contract is listed, so no sale yet"
    ]
    later = SATURDAY + WEEK * 2 + NIGHT * 3
    assert go(book, market, later) == ["no sale in time, so a missed week is cash"]
    account = book.account()
    assert (account.decided, account.records) == (FRIDAY + WEEK * 2, 4)
    assert go(book, market, later + NIGHT) == []
    assert book.account().cash == 1000


def test_a_week_over_before_the_opening_does_not_count(book: Book) -> None:
    tuesday = SATURDAY + NIGHT * 3
    assert go(book, Market(), tuesday) == []
    assert book.account().due == FRIDAY + WEEK
    assert book.account().records == 1


def test_waits_for_fridays_price(book: Book) -> None:
    def late(_last: date, _count: int) -> list[float]:
        raise NotReady("late")

    assert go(book, Market(), SATURDAY, late) == ["waiting for Friday's price"]
    assert book.account().decided is None


def test_an_old_quote_gives_no_value(book: Book) -> None:
    market = Market()
    go(book, market, SATURDAY)
    before = book.account()
    market.change = lambda quote: replace(quote, at=quote.at - timedelta(hours=1))
    assert go(book, market, SATURDAY + NIGHT) == [
        "the quote is not fresh, so no value today"
    ]
    assert book.account() == before


def test_no_value_once_the_contract_expired_during_the_question(book: Book) -> None:
    market = Market()
    go(book, market, SATURDAY)
    before = book.account()
    assert before.sale is not None
    market.slow = 2 * SECOND
    assert go(book, market, before.sale.put.expiry - SECOND) == []
    assert book.account() == before


def test_an_account_too_small_for_one_lot(book: Book) -> None:
    market = Market(*(900_000.0,) * 6)
    put = listed("BTC_USDC-11JAN30-880000-P")
    market.only = [replace(put, created=SATURDAY - NIGHT)]
    assert go(book, market, SATURDAY) == ["the account cannot back one contract"]


def test_last_friday() -> None:
    assert friday_before(datetime(2030, 1, 4, 23, tzinfo=UTC)) == FRIDAY - WEEK
    assert friday_before(datetime(2030, 1, 5, 0, tzinfo=UTC)) == FRIDAY
    assert friday_before(datetime(2030, 1, 11, 23, tzinfo=UTC)) == FRIDAY


def edit(book: Book, statement: str) -> None:
    with closing(sqlite3.connect(book._path)) as db, db:
        db.execute(statement)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE record SET body = replace(body, '0.02', '0.03') WHERE number = 2",
        "UPDATE record SET made = '2030-01-05T04:00:00+00:00' WHERE number = 1",
        "UPDATE record SET digest = 'x' WHERE number = 2",
        "DELETE FROM record WHERE number = 1",
        "DELETE FROM record WHERE number = 2",
        "DELETE FROM record",
        "INSERT INTO record SELECT 3, made, kind, body, digest FROM record LIMIT 1",
        "DROP TABLE record",
        "PRAGMA application_id = 5",
    ],
)
def test_a_changed_file_is_refused(book: Book, statement: str) -> None:
    go(book, Market(), SATURDAY)
    edit(book, statement)
    with pytest.raises(Damaged):
        book.account()


NEXT_TEXT = NEXT.isoformat()


def sold(**change: object) -> dict[str, object]:
    row: dict[str, object] = {
        "friday": "2030-01-11",
        "name": "BTC_USDC-18JAN30-48000-P",
        "spot": 50_000.0,
        "premium": 400.0,
        "quantity": 0.02,
        "mark": 420.0,
        "quoted": NEXT_TEXT,
    }
    return row | change


@pytest.mark.parametrize(
    ("made", "kind", "body"),
    [
        (NEXT, "cash", {"friday": "2030-01-10", "why": "not rising"}),
        (NEXT, "cash", {"friday": "2030-01-04", "why": "not rising"}),
        (NEXT, "cash", {"friday": "2030-02-15", "why": "not rising"}),
        (NEXT, "cash", {"friday": "2030-01-11", "why": "other"}),
        (NEXT, "cash", {"friday": "2030-01-11", "why": TOO_LATE}),
        (NEXT + NIGHT * 2, "cash", {"friday": "2030-01-11", "why": "not rising"}),
        (NEXT - NIGHT, "cash", {"friday": "2030-01-11", "why": "not rising"}),
        (NEXT, "cash", {"friday": "2030-01-11"}),
        (NEXT, "cash", {}),
        (NEXT, "cash", []),
        (NEXT - NIGHT, "sell", sold(quoted=(NEXT - NIGHT).isoformat())),
        (NEXT + NIGHT * 2, "sell", sold(quoted=(NEXT + NIGHT * 2).isoformat())),
        (NEXT, "sell", sold(friday="2030-01-04")),
        (NEXT, "sell", sold(quantity=0.03)),
        (NEXT, "sell", sold(quantity=0.01)),
        (NEXT, "sell", sold(quantity=True)),
        (NEXT, "sell", sold(name="BTC_USDC-25JAN30-48000-P")),
        (NEXT, "sell", sold(name="BTC_USDC-18JAN30-50000-P")),
        (NEXT, "sell", sold(name="P")),
        (NEXT, "sell", sold(spot="50000")),
        (NEXT, "sell", sold(premium=0.0)),
        (NEXT, "sell", sold(premium=True)),
        (NEXT, "sell", sold(premium=10**400)),
        (NEXT, "sell", sold(why=TOO_LATE)),
        (NEXT + NIGHT * 2, "sell", sold(why=TOO_LATE)),
        (NEXT + NIGHT * 400, "cash", {"friday": "2030-01-11", "why": TOO_LATE}),
        (NEXT, "sell", sold(mark=48_000.5)),
        (NEXT, "sell", sold(quoted=None)),
        (NEXT, "sell", sold(quoted="2030-01-12T03:45:00")),
        (NEXT, "sell", sold(quoted=(NEXT + SECOND).isoformat())),
        (NEXT, "sell", sold(quoted=(NEXT - timedelta(minutes=3)).isoformat())),
        (NEXT, "settle", {"name": "BTC_USDC-18JAN30-48000-P", "settled": 5.0}),
        (NEXT, "value", {"mark": 1.0, "quoted": NEXT_TEXT}),
        (NEXT, "open", {"cash": 1000.0}),
        (NEXT, "gift", {"cash": 5.0}),
        (SATURDAY, "cash", {"friday": "2030-01-11", "why": "not rising"}),
        (SATURDAY - SECOND, "cash", {"friday": "2030-01-11", "why": "not rising"}),
        (NEXT.replace(tzinfo=None) + NIGHT * 9, "gift", {}),
    ],
)
def test_impossible_records_are_never_added(
    book: Book, made: datetime, kind: str, body: object
) -> None:
    go(book, Market(), SATURDAY, falling)
    before = book.account()
    with pytest.raises(Damaged):
        book.add(before, made, kind, body)
    assert book.account() == before


@pytest.mark.parametrize(
    ("made", "kind", "body"),
    [
        (NEXT, "settle", {"name": "other", "settled": 50_000.0}),
        (SATURDAY + NIGHT, "settle", {"settled": 50_000.0}),
        (NEXT, "settle", {"settled": 0.0}),
        (NEXT, "settle", {"settled": True}),
        (NEXT, "sell", sold()),
        (NEXT, "cash", {"friday": "2030-01-11", "why": "not rising"}),
        (NEXT, "value", {"mark": 5.0, "quoted": NEXT_TEXT}),
        (
            SATURDAY + NIGHT,
            "value",
            {"mark": -5.0, "quoted": (SATURDAY + NIGHT).isoformat()},
        ),
    ],
)
def test_an_open_contract_cannot_be_escaped(
    book: Book, made: datetime, kind: str, body: dict[str, object]
) -> None:
    go(book, Market(), SATURDAY)
    before = book.account()
    assert before.sale is not None
    if kind == "settle":
        body = {"name": before.sale.put.name} | body
    with pytest.raises(Damaged):
        book.add(before, made, kind, body)
    assert book.account() == before


def test_the_first_record_opens_the_account(book: Book) -> None:
    with pytest.raises(Damaged, match="put_book_damaged"):
        book.add(None, NEXT, "sell", sold())
    with pytest.raises(FoundryError) as caught:
        book.account()
    assert caught.value.code == "put_book"


def refusal(call: Callable[[], object]) -> str:
    with pytest.raises(FoundryError) as caught:
        call()
    return caught.value.detail


def test_private_file_only(tmp_path: Path, book: Book) -> None:
    path, folder = book._path, book._path.parent
    go(book, Market(), SATURDAY)
    assert path.stat().st_mode & 0o777 == 0o600
    for target, good in ((path, 0o600), (folder, 0o700)):
        target.chmod(good | 0o040)
        assert "other users" in refusal(lambda: Book(folder))
        assert "other users" in refusal(book.account)
        target.chmod(good)
    os.link(path, tmp_path / "second")
    assert "second name" in refusal(lambda: Book(folder))
    (tmp_path / "second").unlink()
    Book(folder, create=True)
    path.rename(tmp_path / "elsewhere")
    assert "no simulated account" in refusal(lambda: Book(folder))
    path.symlink_to(tmp_path / "elsewhere")
    for create in (True, False):
        assert "not this user's" in refusal(lambda c=create: Book(folder, create=c))


def test_other_files_are_left_alone(tmp_path: Path, book: Book) -> None:
    folder = tmp_path.resolve() / "campaign"
    folder.mkdir(mode=0o700)
    (folder / "ledger.sqlite").touch()
    assert "empty folder" in refusal(lambda: Book(folder, create=True))
    assert [x.name for x in folder.iterdir()] == ["ledger.sqlite"]
    path = book._path
    path.unlink()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE other(x)")
    path.chmod(0o600)
    for content in (path.read_bytes(), b"", b"not a database" * 100):
        path.write_bytes(content)
        other = Book(path.parent, create=True)
        refusal(lambda b=other: b.start(SATURDAY))
        assert path.read_bytes() == content


def test_example_by_hand() -> None:
    weeks = example()["weeks"]
    assert isinstance(weeks, list) and len(weeks) == 6
    crash, before = weeks[3], weeks[2]
    assert before["strike"] == 48_000 and crash["coin"] == 39_936
    paid = 0.02 * (48_000 - 39_936 + 0.00015 * 39_936)
    assert before["value"] < before["cash"] and crash["value"] == crash["cash"]
    assert crash["cash"] == pytest.approx(before["cash"] - paid, abs=0.011)
    assert example() == example()


def test_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path.resolve() / "book"
    base = ["--root", str(tmp_path), "put-book"]
    assert cli.main([*base, "example"]) == 0
    assert json.loads(capsys.readouterr().out)["invented"] is True
    assert cli.main([*base, "status", "--folder", str(folder)]) != 0
    capsys.readouterr()
    assert not folder.exists()
    market = Market()
    market.now = SATURDAY

    def fixed(
        book: Book, _real: object, closes: put_book.Closes, _clock: object
    ) -> list[str]:
        return step(book, market, closes, lambda: market.now)

    monkeypatch.setattr(put_book, "step", fixed)
    monkeypatch.setattr(put_book.Feed, "closes", lambda s, p, d, n: rising(d, n))
    assert cli.main([*base, "step", "--folder", str(folder)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["simulated"] is True and shown["today"] == ["sold one week's put"]
    assert cli.main([*base, "status", "--folder", str(folder)]) == 0
    assert json.loads(capsys.readouterr().out)["sales"] == 1
    account = Book(folder).account()
    assert isinstance(account, Account)
    assert status(account)["open_contract"] is not None


def test_command_reports_a_silent_venue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def silent(*_: object) -> list[str]:
        raise Unusable("The option venue did not answer")

    monkeypatch.setattr(put_book, "step", silent)
    args = ["put-book", "step", "--folder", str(tmp_path.resolve() / "b")]
    assert cli.main(["--root", str(tmp_path), *args]) != 0
    assert "put_book_quotes" in "".join(capsys.readouterr())
    monkeypatch.undo()
    (tmp_path / "b" / "book.sqlite").write_bytes(b"something else")
    (tmp_path / "b" / "step.lock").unlink()
    (tmp_path / "b" / "book.sqlite").chmod(0o600)
    assert cli.main(["--root", str(tmp_path), *args]) != 0
    assert [x.name for x in (tmp_path / "b").iterdir()] == ["book.sqlite"]


def test_command_runs_by_itself(tmp_path: Path) -> None:
    other = ["--root", str(tmp_path), "--minute-study", "x", "put-book", "example"]
    assert cli.main(other) != 0
