"""Invented observations and real local SQLite transactions. No market data."""

import hashlib
import sqlite3
import subprocess
import sys
from contextlib import closing
from decimal import localcontext

import pytest

from signal_foundry.trading.market_archive import (
    DAY_MS,
    HOUR_MS,
    MAX_ROWS,
    ArchiveError,
    MarketArchive,
    Observation,
    Receipt,
    Series,
)

T = 1_704_067_200_000
H = HOUR_MS
F = T + 2 * DAY_MS
A, B, C = ("a" * 64, "b" * 64, "c" * 64)
SPOT = Series("binance", "spot-1h", "BTCUSDT")
DAILY = Series("binance", "spot-1d", "BTCUSDT")
BTC = Series("binance", "perp-1h", "BTCUSDT")
ETH = Series("binance", "perp-1h", "ETHUSDT")
FUNDING = Series("binance", "funding", "ETHUSDT")
QUOTE = Series("alpaca", "quote", "BTC/USD")
BILL = Series("fred", "bill-1d", "DTB3")
BAR = ("10", "15", "8", "12")
NEW = (*BAR[:3], "13")
VOLUME = ("2", "24")


@pytest.fixture
def archive(tmp_path):
    return MarketArchive.create(tmp_path / "quotes #2?.sqlite")


def test_revisions_are_ordered_by_receipt_even_after_a_restart(tmp_path):
    path = tmp_path / "receipts.sqlite"
    store = MarketArchive.create(path)
    rows = [(T, BAR), (T + H, NEW)]
    # The replacement arrives in the database first. Both files were retained.
    store.ingest(BTC, [(T, NEW)], sha256=B, fetched_ms=F + 1)
    assert store.ingest(BTC, rows, sha256=A, fetched_ms=F) == Receipt(A, F, 2, False)
    old = Observation(T, BAR, F, A)
    new = Observation(T, NEW, F + 1, B)
    intact = Observation(T + H, NEW, F, A)
    store = MarketArchive(path)
    assert store.read(BTC, T, T + 2 * H, as_of_ms=F - 1) == ()
    assert store.read(BTC, T, T + 2 * H, as_of_ms=F) == (old, intact)
    assert store.read(BTC, T, T + 2 * H, as_of_ms=F + 1) == (new, intact)
    assert store.read(BTC, T, T + H, as_of_ms=F + 1) == (new,)
    assert store.history(BTC, T, as_of_ms=F) == (old,)
    assert store.history(BTC, T, as_of_ms=F + 1) == (old, new)
    before = path.read_bytes()
    assert store.ingest(BTC, reversed(rows), sha256=A, fetched_ms=F + 5) == Receipt(
        A, F, 2, True
    )
    with pytest.raises(ArchiveError, match="Replayed"):
        store.ingest(BTC, [(T, NEW), rows[1]], sha256=A, fetched_ms=F + 2)
    assert path.read_bytes() == before


def test_provider_instrument_interval_and_cash_zero_are_independent(archive):
    cases = [
        (SPOT, BAR + VOLUME + ("7",)),
        (DAILY, BAR + VOLUME),
        (BTC, BAR),
        (ETH, NEW + ("0",)),
        (FUNDING, ("8", "-0.0000123")),
        (Series("binance", "funding", "BTCUSDT"), ("4", "0")),
        (QUOTE, ("99.2", "99.3", "3", "4.5")),
        (BILL, ("-0.2",)),
    ]
    for series, values in cases:
        assert not archive.ingest(series, [(T, values)], sha256=A, fetched_ms=F).replay
    for series, values in cases:
        assert archive.read(series, T, F, as_of_ms=F) == (Observation(T, values, F, A),)
    assert archive.history(QUOTE, T + 1, as_of_ms=F) == ()


def test_subsecond_events_keep_fixed_point_precision(archive):
    value = "123456789012345678901234.123456789012345678"
    with localcontext() as context:
        context.prec = 5
        archive.ingest(QUOTE, [(T + 7, (value, value))], sha256=A, fetched_ms=T + 8)
        assert archive.history(QUOTE, T + 7, as_of_ms=T + 8)[0].values == (value, value)
        archive.ingest(FUNDING, [(T + 93, ("8", "-0.0"))], sha256=B, fetched_ms=F)
        assert archive.history(FUNDING, T + 93, as_of_ms=F)[0].values == ("8", "0")


def test_repeated_timestamps_and_conflicts_are_checked_before_lock(archive):
    alternate = ("010", "15.000", "08.0", "12.0")
    duplicate = [(T, BAR), (T, alternate)]
    receipt = archive.ingest(BTC, duplicate, sha256=A, fetched_ms=F)
    assert receipt.rows == 1
    assert archive.ingest(BTC, [(T, alternate)], sha256=A, fetched_ms=F).replay
    with pytest.raises(ArchiveError, match="Conflicting event"):
        archive.ingest(BTC, [(T, NEW), (T, BAR)], sha256=B, fetched_ms=F + 1)
    assert archive.history(BTC, T, as_of_ms=F + 1) == (Observation(T, BAR, F, A),)


@pytest.mark.parametrize(
    ("series", "step", "values"),
    [
        (SPOT, H, BAR + VOLUME),
        (DAILY, DAY_MS, BAR + VOLUME),
        (BTC, H, BAR),
        (ETH, H, NEW),
    ],
)
def test_detect_and_repair_both_edges_and_a_middle_gap(archive, series, step, values):
    window = [T + i * step for i in range(5)]
    stop = T + 5 * step
    assert archive.missing(series, T, stop, as_of_ms=stop) == tuple(window)
    archive.ingest(
        series, [(t, values) for t in window[1::2]], sha256=A, fetched_ms=stop
    )
    assert archive.missing(series, T, stop, as_of_ms=stop) == tuple(window[::2])
    archive.ingest(
        series, [(t, values) for t in window[::2]], sha256=B, fetched_ms=stop + 1
    )
    assert archive.missing(series, T, stop, as_of_ms=stop) == tuple(window[::2])
    assert archive.missing(series, T, stop, as_of_ms=stop + 1) == ()


@pytest.mark.parametrize(
    ("series", "event", "fields"),
    [
        (SPOT, T, BAR),
        (BTC, T + 1, BAR),
        (BTC, T, ("1", "0", "1", "1")),
        (ETH, T, ("1", "2", "2", "2")),
        (ETH, T, ("1", "2", "0", "1")),
        (BTC, T, BAR + ("1.1",)),
        (SPOT, T, BAR + ("-1", "1")),
        (FUNDING, T, ("25", "-0.01")),
        (FUNDING, T, ("0", "0")),
        (FUNDING, T, ("8", "1e-19")),
        (FUNDING, T, ("8", "NaN")),
        (QUOTE, T, ("2", "1")),
        (QUOTE, T, ("0", "1")),
        (QUOTE, T, ("1", "1", "1")),
        (QUOTE, T, ("1", "2", "-1", "2")),
        (QUOTE, T, ("1", "2", "1", "Inf")),
        (BILL, T + 1, ("1",)),
        (BILL, T, ("1", "2")),
        (BILL, T, ("0" * 25,)),
        (BILL, T, ("0." + "0" * 19,)),
        (BILL, T, (0.125,)),
        (BILL, T, ("１２",)),
        (BILL, T, ("1\n",)),
        (BILL, T, ()),
        (BTC, T // 1000, BAR),
        (BTC, T * 1000, BAR),
        (BTC, True, BAR),
        (BTC, T, list(BAR)),
    ],
)
def test_refuse_bad_observations(archive, series, event, fields):
    with pytest.raises(ArchiveError):
        archive.ingest(series, [(event, fields)], sha256=A, fetched_ms=F)
    assert archive.read(series, T, F, as_of_ms=F) == ()


@pytest.mark.parametrize(
    "series",
    [
        ("alpaca", "spot-1h", "BTCUSDT"),
        ("fred", "bill-1d", "OTHER"),
        ("binance", "funding", "BTC/USD"),
        ("alpaca", "quote", "btc/USD"),
        ("alpaca", "quote", "XYZ';DROP"),
        ("binance", "spot-1s", "BTCUSDT"),
        ("binance", "perp-1h", None),
    ],
)
def test_reject_ambiguous_series(series):
    with pytest.raises(ArchiveError):
        Series(*series)


def test_no_incomplete_candles_or_future_observations(archive):
    for series, values, earliest in [
        (BTC, BAR, T + H),
        (DAILY, BAR + VOLUME, T + DAY_MS),
        (QUOTE, ("1", "2"), T - 2_000),
        (FUNDING, ("8", "0"), T),
        (BILL, ("1",), T),
    ]:
        with pytest.raises(ArchiveError):
            archive.ingest(series, [(T, values)], sha256=A, fetched_ms=earliest - 1)
        assert (
            archive.ingest(series, [(T, values)], sha256=A, fetched_ms=earliest).rows
            == 1
        )
    with pytest.raises(ArchiveError, match="future"):
        archive.ingest(BTC, [(T, BAR)], sha256=C, fetched_ms=4_102_444_799_999)


def test_window_and_source_bounds(archive):
    for bad in ("", None, "A" * 64, "z" * 64, "b" * 63, B + "1"):
        with pytest.raises(ArchiveError):
            archive.ingest(BTC, [(T, BAR)], sha256=bad, fetched_ms=F)
    for bad_batch in (None, [], [(T,)], [(T, BAR, True)]):
        with pytest.raises(ArchiveError):
            archive.ingest(BTC, bad_batch, sha256=A, fetched_ms=F)
    for series in (QUOTE, FUNDING, BILL):
        with pytest.raises(ArchiveError):
            archive.missing(series, T, F, as_of_ms=F)
    for a, b, f in (
        (T, F, F - 1),
        (T, T, F),
        (T + 1, F, F),
        (T, F - 1, F),
        (F, T, F),
        (T, T + (MAX_ROWS + 1) * H, T + (MAX_ROWS + 1) * H),
    ):
        with pytest.raises(ArchiveError):
            archive.missing(BTC, a, b, as_of_ms=f)
    with pytest.raises(ArchiveError):
        archive.read(BTC, F, T, as_of_ms=F)
    with pytest.raises(ArchiveError):
        archive.read(BTC, T, F, as_of_ms=1.25)
    with pytest.raises(ArchiveError):
        archive.history(BTC, T, as_of_ms=False)


def test_equal_receipt_collision_undoes_earlier_rows_and_receipt(tmp_path):
    path = tmp_path / "conflict.sqlite"
    store = MarketArchive.create(path)
    store.ingest(BTC, [(T + H, BAR)], sha256=A, fetched_ms=F)
    before = hashlib.sha256(path.read_bytes()).digest()
    batch = [(T, BAR), (T + H, NEW)]
    with pytest.raises(ArchiveError, match="conflicts") as error:
        store.ingest(BTC, batch, sha256=B, fetched_ms=F)
    assert isinstance(error.value.__cause__, sqlite3.IntegrityError)
    assert hashlib.sha256(path.read_bytes()).digest() == before
    restarted = MarketArchive(path)
    assert restarted.missing(BTC, T, T + 2 * H, as_of_ms=F) == (T,)
    assert not restarted.ingest(BTC, batch, sha256=B, fetched_ms=F + 1).replay
    assert restarted.missing(BTC, T, T + 2 * H, as_of_ms=F + 1) == ()


def test_an_uncommitted_writer_does_not_look_like_a_receipt(tmp_path):
    path = tmp_path / "contended.sqlite"
    store = MarketArchive.create(path)
    with closing(sqlite3.connect(path)) as other:
        other.execute("BEGIN IMMEDIATE")
        other.execute("INSERT INTO batch VALUES ('temporary','x',0,0)")
        assert (tmp_path / "contended.sqlite-journal").is_file()
        with pytest.raises(ArchiveError) as error:
            store.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
        assert error.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_BUSY
        assert store.history(BTC, T, as_of_ms=F) == ()
        # A raw file close in this process could cancel the first writer's
        # lock. Check with an independent SQLite process before rolling back.
        program = """
import sqlite3, sys
db = sqlite3.connect(sys.argv[1], uri=True, timeout=0)
try:
    db.execute("BEGIN IMMEDIATE")
except sqlite3.OperationalError as exc:
    if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
        sys.exit(0)
    raise
sys.exit(1)
"""
        subprocess.run(
            [sys.executable, "-ISB", "-c", program, path.as_uri() + "?mode=rw"],
            timeout=10,
            check=True,
        )
        other.rollback()
    assert not store.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F).replay


def test_interrupted_commit_cannot_report_success(archive, monkeypatch):
    connect = sqlite3.connect

    def fail_commit(*args, **kwargs):
        db = connect(*args, **kwargs)

        def reject(action, verb, *rest):
            if action == sqlite3.SQLITE_TRANSACTION and verb == "COMMIT":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(reject)
        return db

    with monkeypatch.context() as local:
        local.setattr(sqlite3, "connect", fail_commit)
        with pytest.raises(ArchiveError) as error:
            archive.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
        assert error.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_AUTH
    assert archive.history(BTC, T, as_of_ms=F) == ()
    assert not archive.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F).replay


def test_input_iterator_finishes_before_writer_reservation(tmp_path):
    path = tmp_path / "batch.sqlite"
    store = MarketArchive.create(path)

    def broken():
        yield T, BAR
        with closing(sqlite3.connect(path, timeout=0)) as second:
            second.execute("BEGIN IMMEDIATE")
            second.rollback()
        raise OSError("source incomplete")

    with pytest.raises(OSError, match="source incomplete"):
        store.ingest(BTC, broken(), sha256=A, fetched_ms=F)
    assert store.read(BTC, T, F, as_of_ms=F) == ()


def test_limits_count_duplicates_and_never_truncate_reads(archive):
    def duplicates():
        for _ in range(MAX_ROWS + 1):
            yield T, BAR
        pytest.fail("iterator consumed beyond the ceiling")

    with pytest.raises(ArchiveError, match="Too many"):
        archive.ingest(BTC, duplicates(), sha256=A, fetched_ms=F)
    values = ("5", "6")
    rows = ((T + i, values) for i in range(MAX_ROWS))
    assert archive.ingest(QUOTE, rows, sha256=B, fetched_ms=F).rows == MAX_ROWS
    archive.ingest(QUOTE, [(T + MAX_ROWS, values)], sha256=C, fetched_ms=F)
    with pytest.raises(ArchiveError, match="Narrow"):
        archive.read(QUOTE, T, F, as_of_ms=F)
    assert len(archive.read(QUOTE, T, T + MAX_ROWS, as_of_ms=F)) == MAX_ROWS


def test_private_files_never_replace_an_existing_archive(tmp_path):
    path = tmp_path / "archive.sqlite"
    with pytest.raises(ArchiveError):
        MarketArchive(path)
    assert not path.exists()
    with pytest.raises(ArchiveError):
        MarketArchive.create(tmp_path / "nonexistent" / "bad.sqlite")
    assert not (tmp_path / "nonexistent").exists()
    original = MarketArchive.create(path)
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(ArchiveError):
        MarketArchive.create(path)
    path.rename(tmp_path / "old.sqlite")
    with pytest.raises(ArchiveError):
        original.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
    assert not path.exists()
    MarketArchive.create(path)
    with pytest.raises(ArchiveError, match="replaced"):
        original.read(BTC, T, F, as_of_ms=F)


def test_permission_and_link_changes_fail_closed(tmp_path):
    folder = tmp_path / "owner"
    folder.mkdir(mode=0o700)
    path = folder / "archive.sqlite"
    store = MarketArchive.create(path)
    for target, permissive, restore in [(folder, 0o750, 0o700), (path, 0o644, 0o600)]:
        target.chmod(permissive)
        with pytest.raises(ArchiveError):
            store.read(BTC, T, F, as_of_ms=F)
        with pytest.raises(ArchiveError):
            store.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
        target.chmod(restore)
    link = tmp_path / "link.sqlite"
    link.symlink_to(path)
    with pytest.raises(ArchiveError):
        MarketArchive(link)
    alias = tmp_path / "alias"
    alias.symlink_to(folder, target_is_directory=True)
    with pytest.raises(ArchiveError):
        MarketArchive.create(alias / "elsewhere.sqlite")
    assert not (folder / "elsewhere.sqlite").exists()
    other = tmp_path / "hard.sqlite"
    other.hardlink_to(path)
    with pytest.raises(ArchiveError):
        store.read(BTC, T, F, as_of_ms=F)


@pytest.mark.parametrize(
    "statement",
    [
        "PRAGMA application_id=0",
        "PRAGMA user_version=99",
        "CREATE TABLE unexpected(x)",
        "DROP INDEX receipt",
    ],
)
def test_incompatible_schema_is_not_upgraded_or_written(tmp_path, statement):
    path = tmp_path / "version.sqlite"
    store = MarketArchive.create(path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(statement)
    before = path.read_bytes()
    with pytest.raises(ArchiveError, match="schema"):
        MarketArchive(path)
    with pytest.raises(ArchiveError, match="schema"):
        store.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
    assert path.read_bytes() == before


def test_corrupt_rows_are_not_silently_accepted_as_a_replay(tmp_path):
    path = tmp_path / "history.sqlite"
    store = MarketArchive.create(path)
    store.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE observation SET payload='10 15 8 NaN'")
    with pytest.raises(ArchiveError):
        store.history(BTC, T, as_of_ms=F)
    with pytest.raises(ArchiveError, match="Replayed"):
        store.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM observation")
    with pytest.raises(ArchiveError, match="Replayed"):
        store.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)


@pytest.mark.parametrize(
    ("raw", "plain"),
    [
        ("1.2E-7", "0.00000012"),
        ("-1.2e-07", "-0.00000012"),
        ("1e-6", "0.000001"),
        ("-1E-18", "-0.000000000000000001"),
        ("12.00E-18", "0.000000000000000012"),
        ("2.50E+0", "2.5"),
        ("1E+23", "1" + "0" * 23),
        ("0e-24", "0"),
    ],
)
def test_funding_scientific_form_is_exact_and_replayable(archive, raw, plain):
    with localcontext() as context:
        context.prec = 1
        archive.ingest(FUNDING, [(T, ("8", raw))], sha256=A, fetched_ms=F)
        row = archive.history(FUNDING, T, as_of_ms=F)[0]
        assert row.values == ("8", plain)
        assert archive.ingest(FUNDING, [(T, row.values)], sha256=A, fetched_ms=F).replay


@pytest.mark.parametrize(
    "rate",
    [
        "1E-999999",
        "0e+25",
        "1.01E-18",
        "1e+24",
        "0." + ("1" * 19) + "e0",
        "1e000",
        "1_e3",
        "1e+",
        "1" * 4000 + "e1",
    ],
)
def test_no_expansion_or_rounding_outside_fixed_point(archive, rate):
    with pytest.raises(ArchiveError):
        archive.ingest(
            FUNDING, [(T, ("8", "0")), (T + 1, ("8", rate))], sha256=A, fetched_ms=F
        )
    assert archive.history(FUNDING, T, as_of_ms=F) == ()


@pytest.mark.parametrize(
    ("series", "values"),
    [
        (FUNDING, ("8e0", "0")),
        (BILL, ("1e-6",)),
        (QUOTE, ("1e0", "2")),
        (BTC, (*BAR[:3], "1e1")),
    ],
)
def test_only_a_funding_rate_accepts_scientific_form(archive, series, values):
    with pytest.raises(ArchiveError):
        archive.ingest(series, [(T, values)], sha256=A, fetched_ms=F)


@pytest.mark.parametrize("lead", [-15, 0, 1, 700, 2000])
def test_quote_visibility_requires_both_clocks(archive, lead):
    event = T + lead
    values = ("1", "2")
    archive.ingest(QUOTE, [(event, values)], sha256=A, fetched_ms=T)
    visible = max(T, event)
    for cutoff in (visible - 1, visible):
        want = () if cutoff < visible else (Observation(event, values, T, A),)
        assert archive.history(QUOTE, event, as_of_ms=cutoff) == want
        assert archive.read(QUOTE, T - H, T + H, as_of_ms=cutoff) == want


@pytest.mark.parametrize(
    ("fault", "at"),
    [
        ("UPDATE observation SET fetched=fetched-1", F - 1),
        ("UPDATE batch SET fetched=fetched+1", F),
        ("DELETE FROM batch", F),
        ("UPDATE batch SET samples=0", F),
        ("UPDATE batch SET samples=10001", F),
    ],
)
def test_a_bad_receipt_cannot_move_a_price_into_the_past(tmp_path, fault, at):
    path = tmp_path / "receipt.sqlite"
    store = MarketArchive.create(path)
    store.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute(fault)
    for query in (
        lambda: store.read(BTC, T, T + H, as_of_ms=at),
        lambda: store.history(BTC, T, as_of_ms=at),
        lambda: store.missing(BTC, T, T + H, as_of_ms=at),
    ):
        with pytest.raises(ArchiveError, match="receipt"):
            query()


@pytest.mark.parametrize("corrupt", [T + 2 * H - 1, F + H])
def test_matching_clocks_must_still_be_possible(tmp_path, monkeypatch, corrupt):
    # A retry after an incomplete candle closes cannot validate the old receipt.
    # The two stored clocks may agree while both lie outside the feasible window.
    monkeypatch.setattr("time.time_ns", lambda: F * 1_000_000)
    path = tmp_path / "impossible.sqlite"
    store = MarketArchive.create(path)
    rows = [(T + H, NEW), (T, BAR)]
    store.ingest(BTC, rows, sha256=A, fetched_ms=F)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE observation SET fetched=?", (corrupt,))
        db.execute("UPDATE batch SET fetched=?", (corrupt,))
    before = path.read_bytes()
    for attempt in (
        lambda: store.ingest(BTC, rows, sha256=A, fetched_ms=F),
        lambda: store.read(BTC, T, T + 2 * H, as_of_ms=F + H),
        lambda: store.history(BTC, T + H, as_of_ms=F + H),
        lambda: store.missing(BTC, T, T + 2 * H, as_of_ms=F + H),
    ):
        with pytest.raises(ArchiveError, match="candle|future"):
            attempt()
    assert path.read_bytes() == before


def test_an_old_file_after_a_correction_is_not_another_revision(archive):
    archive.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
    archive.ingest(BTC, [(T, NEW)], sha256=B, fetched_ms=F + 1)
    replay = archive.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F + 2)
    assert replay.replay and replay.fetched_ms == F
    assert archive.read(BTC, T, T + H, as_of_ms=F + 2)[0].values == NEW
    archive.ingest(BTC, [(T, BAR)], sha256=C, fetched_ms=F + 3)
    assert [row.sha256 for row in archive.history(BTC, T, as_of_ms=F + 3)] == [A, B, C]


def _spill(path):
    # Spill uncommitted pages to a real, disposable database. A normal close
    # would roll back immediately, so end just the test child without cleanup.
    program = """
import os, sqlite3, sys
db=sqlite3.connect(sys.argv[1],uri=True)
db.execute("PRAGMA synchronous=FULL")
db.execute("PRAGMA cache_size=4")
db.execute("PRAGMA cache_spill=ON")
db.execute("BEGIN IMMEDIATE")
db.execute("DELETE FROM observation")
db.execute("CREATE TABLE spill(value BLOB)")
db.executemany("INSERT INTO spill VALUES(zeroblob(1024))", [()] * 512)
os._exit(17)
"""
    child = subprocess.run(
        [sys.executable, "-ISB", "-c", program, path.as_uri() + "?mode=rw"], timeout=15
    )
    assert child.returncode == 17
    with pytest.raises(ArchiveError) as error:
        MarketArchive(path)
    assert error.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_READONLY_ROLLBACK


def test_recover_after_a_writer_dies_during_an_uncommitted_spill(tmp_path):
    path = tmp_path / "crash.sqlite"
    archive = MarketArchive.create(path)
    archive.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
    _spill(path)
    writer = MarketArchive.resume(path)
    assert writer.read(BTC, T, F, as_of_ms=F) == (Observation(T, BAR, F, A),)
    assert writer.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F).replay
    writer.ingest(BTC, [(T, NEW)], sha256=B, fetched_ms=F + 1)
    assert MarketArchive.resume(path).read(BTC, T, F, as_of_ms=F + 1)[0].values == NEW


@pytest.mark.parametrize("wrong", ["unrelated", "version", "identity"])
def test_foreign_hot_file_and_journal_stay_byte_identical(tmp_path, wrong):
    path = tmp_path / "do-not-recover.sqlite"
    if wrong == "unrelated":
        path.touch(mode=0o600)
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE observation(note TEXT)")
    else:
        retained = MarketArchive.create(path)
        with closing(sqlite3.connect(path)) as db:
            if wrong == "version":
                db.execute("PRAGMA user_version=999")
            else:
                db.execute("PRAGMA application_id=1234")
    _spill(path)

    def digests():
        return {
            p.name: hashlib.sha256(p.read_bytes()).digest() for p in tmp_path.iterdir()
        }

    initial = digests()
    assert path.name + "-journal" in initial
    with pytest.raises(ArchiveError):
        MarketArchive.resume(path)
    assert digests() == initial
    if wrong != "unrelated":
        with pytest.raises(ArchiveError):
            retained.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
        assert digests() == initial


@pytest.mark.parametrize("suffix", ["-journal", "-shm", "-wal"])
def test_create_refuses_orphaned_recovery_files(tmp_path, suffix):
    orphan = tmp_path / ("lost.sqlite" + suffix)
    orphan.write_bytes(b"preserve")
    path = tmp_path / "lost.sqlite"
    with pytest.raises(ArchiveError, match="recovery files"):
        MarketArchive.create(path)
    assert not path.exists() and orphan.read_bytes() == b"preserve"


def test_stat_error_cannot_be_mistaken_for_an_absent_journal(tmp_path, monkeypatch):
    path = tmp_path / "closed.sqlite"
    store = MarketArchive.create(path)
    original = type(path).lstat

    def inspect(candidate):
        if candidate.name.endswith("-journal"):
            raise PermissionError()
        return original(candidate)

    with monkeypatch.context() as local:
        local.setattr(type(path), "lstat", inspect)
        with pytest.raises(ArchiveError, match="inspect") as error:
            store.ingest(BTC, [(T, BAR)], sha256=A, fetched_ms=F)
        assert isinstance(error.value.__cause__, PermissionError)
    assert store.history(BTC, T, as_of_ms=F) == ()


def test_recovery_timeout_preserves_both_files(tmp_path, monkeypatch):
    path = tmp_path / "timeout.sqlite"
    MarketArchive.create(path)
    _spill(path)
    journal = tmp_path / "timeout.sqlite-journal"
    before = path.read_bytes(), journal.read_bytes()

    def timeout(args, **options):
        assert args[:3] == [sys.executable, "-ISB", "-c"]
        assert options["env"] == {} and options["timeout"] == 5
        raise subprocess.TimeoutExpired(args, options["timeout"])

    with monkeypatch.context() as local:
        local.setattr(subprocess, "run", timeout)
        with pytest.raises(ArchiveError, match="header") as error:
            MarketArchive.resume(path)
        assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
    assert (path.read_bytes(), journal.read_bytes()) == before


@pytest.mark.parametrize("fault", ["permission", "link"])
def test_recovery_needs_a_private_journal(tmp_path, fault):
    path = tmp_path / "unsafe.sqlite"
    MarketArchive.create(path)
    _spill(path)
    journal = tmp_path / "unsafe.sqlite-journal"
    if fault == "permission":
        journal.chmod(0o644)
    else:
        (tmp_path / "alias").hardlink_to(journal)
    before = path.read_bytes(), journal.read_bytes()
    with pytest.raises(ArchiveError):
        MarketArchive.resume(path)
    assert (path.read_bytes(), journal.read_bytes()) == before


def test_resume_never_initializes_or_repairs_an_unrelated_file(tmp_path):
    path = tmp_path / "unknown.sqlite"
    with pytest.raises(ArchiveError):
        MarketArchive.resume(path)
    assert not path.exists()
    path.touch(mode=0o600)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE unrelated(event TEXT)")
    before = path.read_bytes()
    with pytest.raises(ArchiveError, match="schema"):
        MarketArchive.resume(path)
    assert path.read_bytes() == before
