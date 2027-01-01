"""Invented candles only. No real price belongs in this file."""

import hashlib
import sqlite3
import zipfile
from contextlib import closing
from dataclasses import replace
from decimal import Decimal, localcontext

import pytest

from signal_foundry.trading.crypto_history import (
    Archive,
    Closed,
    CryptoHistory,
    HistoryError,
    build,
    parse,
)

DAY = 86400
T0 = 1_700_006_400  # a midnight
CLOSED = Closed("later", T0 + 3 * DAY, T0 + 5 * DAY, "AAAUSDT", "invented test")


def stamps(start, seconds=DAY, unit=1000):
    return str(start * unit), str((start + seconds) * unit - 1)


def row(day, *, open_="10.0", high="12", low="9", close="11", volume="5", micro=False):
    first, last = stamps(T0 + day * DAY, unit=1_000_000 if micro else 1000)
    return [first, open_, high, low, close, volume, last, "50.5", "7", "0", "0", "0"]


def pack(folder, name, rows, *, days=5, seconds=DAY, start=0, members=1):
    path = folder / f"{name}.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for number in range(members):
            archive.writestr(f"{number}.csv", "\n".join(",".join(r) for r in rows))
    return Archive(
        path,
        f"https://example.invalid/{name}",
        hashlib.sha256(path.read_bytes()).hexdigest(),
        T0 + 90 * DAY,
        name.split("-")[0],
        seconds,
        T0 + start * DAY,
        T0 + (start + days) * DAY,
    )


@pytest.fixture
def made(tmp_path):
    files = [
        pack(tmp_path, "AAAUSDT-1", [row(0), row(1), row(3), row(4)]),
        pack(tmp_path, "BBBUSDT-1", [row(d, micro=True) for d in range(5)]),
    ]
    target = tmp_path / "crypto.sqlite"
    return target, build(target, files, [CLOSED]), files


def test_text_gaps_sources_and_mode_survive(made):
    target, receipt, files = made
    assert (receipt.sources, receipt.candles, receipt.refused) == (2, 9, 0)
    assert target.stat().st_mode & 0o777 == 0o400
    with CryptoHistory(target, receipt.sha256) as history:
        got = list(history.candles("AAAUSDT", DAY, T0, T0 + 5 * DAY))
        assert [(c.start - T0) // DAY for c in got] == [0, 1, 3, 4]
        assert (got[0].open, got[0].quote_volume, got[0].trades) == ("10.0", "50.5", 7)
        assert history.turnover(T0, T0 + 2 * DAY) == {
            "AAAUSDT": Decimal("101.0"),
            "BBBUSDT": Decimal("101.0"),
        }
    with closing(sqlite3.connect(target)) as db:
        assert db.execute("SELECT url, sha256, candles FROM source").fetchall() == [
            (item.url, item.sha256, count)
            for item, count in zip(files, (4, 5), strict=True)
        ]


def test_file_order_does_not_change_the_database(made, tmp_path):
    _, receipt, files = made
    assert build(tmp_path / "again.sqlite", files[::-1], [CLOSED]) == receipt


def test_closed_dates_need_the_period_named(made):
    target, receipt, _ = made
    with CryptoHistory(target, receipt.sha256) as history:
        for start, stop in ((0, 4), (3, 4), (4, 9), (0, 9)):
            span = T0 + start * DAY, T0 + stop * DAY
            for opened in (None, "other"):
                with pytest.raises(HistoryError, match="closed period: later"):
                    history.candles("BBBUSDT", DAY, *span, opened=opened)
                with pytest.raises(HistoryError, match="closed period: later"):
                    history.turnover(*span, opened=opened)
            assert list(history.candles("BBBUSDT", DAY, *span, opened="later"))
            assert history.turnover(*span, opened="later")
            assert list(history.candles("AAAUSDT", DAY, *span))
        assert len(list(history.candles("BBBUSDT", DAY, T0, T0 + 3 * DAY))) == 3
        with pytest.raises(HistoryError, match="date range"):
            history.candles("BBBUSDT", DAY, T0, T0)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"open_": "nan"}, "number"),
        ({"close": "-1"}, "number"),
        ({"volume": "1e5"}, "number"),
        ({"low": "0"}, "price order"),
        ({"low": "10.5"}, "price order"),
        ({"high": "10.9"}, "price order"),
    ],
)
def test_bad_values_refuse_the_file(tmp_path, change, why):
    with pytest.raises(HistoryError, match=why):
        parse(pack(tmp_path, "AAAUSDT-1", [row(0, **change)]))


@pytest.mark.parametrize(
    ("place", "value", "why"),
    [
        (0, "abc", "timestamp"),
        (0, str(T0), "timestamp"),
        (0, f"{T0}001", "daily candle starts"),
        (0, f"{T0 + 3600}000", "daily candle starts"),
        (0, f"{T0 + 1695}000", "daily candle starts"),
        (0, f"{T0 - DAY}000", "outside"),
        (0, f"{T0 + 5 * DAY}000", "outside"),
        (8, "1.5", "trade count"),
        (6, f"{T0 + DAY}000", "daily candle ends"),
        (6, f"{T0 - 1}999", "daily candle ends"),
        (6, "0", "timestamp"),
        (6, f"{T0 + 1}000000", "timestamp"),
    ],
)
def test_bad_times_and_counts_refuse_the_file(tmp_path, place, value, why):
    bad = row(0)
    bad[place] = value
    with pytest.raises(HistoryError, match=why):
        parse(pack(tmp_path, "AAAUSDT-1", [bad]))


@pytest.mark.parametrize(
    ("rows", "why"),
    [
        ([], "empty"),
        ([row(1), row(0)], "order"),
        ([row(0), row(0)], "order"),
        ([row(0)[:11]], "width"),
    ],
)
def test_bad_shapes_refuse_the_file(tmp_path, rows, why):
    with pytest.raises(HistoryError, match=why):
        parse(pack(tmp_path, "AAAUSDT-1", rows))


def test_only_a_leading_header_is_skipped(tmp_path):
    head = ["open_time", *["x"] * 11]
    assert len(parse(pack(tmp_path, "AAAUSDT-1", [head, row(0)]))[0]) == 1
    with pytest.raises(HistoryError, match="timestamp"):
        parse(pack(tmp_path, "AAAUSDT-2", [row(0), head]))


def test_identity_and_archive_faults(tmp_path):
    good = pack(tmp_path, "AAAUSDT-1", [row(0)])
    for change, why in (
        ({"sha256": "0" * 64}, "checksum"),
        ({"sha256": "x"}, "provenance"),
        ({"retrieved": good.stop - 1}, "provenance"),
        ({"symbol": "../x"}, "symbol"),
        ({"seconds": 60}, "interval"),
        ({"stop": good.start}, "interval"),
        ({"stop": good.stop - 1}, "interval"),
        ({"start": good.start + 3600}, "interval"),
    ):
        with pytest.raises(HistoryError, match=why):
            parse(replace(good, **change))
    with pytest.raises(HistoryError, match="unreadable"):
        parse(pack(tmp_path, "AAAUSDT-3", [row(0)], members=2))
    good.path.write_bytes(b"not a zip")
    digest = hashlib.sha256(b"not a zip").hexdigest()
    with pytest.raises(HistoryError, match="unreadable"):
        parse(replace(good, sha256=digest))


def test_a_failed_build_leaves_nothing(tmp_path):
    target = tmp_path / "crypto.sqlite"
    good = pack(tmp_path, "AAAUSDT-1", [row(0)])
    again = pack(tmp_path, "AAAUSDT-2", [row(0)])
    bad = pack(tmp_path, "BBBUSDT-9", [row(0, low="0")])
    backwards = replace(CLOSED, stop=CLOSED.start)
    for files, closed, why in (
        ([], [], "no files"),
        ([good, again], [], "repeated"),
        ([good, good], [], "repeated"),
        ([good, bad], [], "BBBUSDT-9.zip: price order"),
        ([good], [CLOSED, CLOSED], "repeated"),
        ([good], [backwards], "closed period"),
        ([good], [replace(CLOSED, start=CLOSED.start + 60)], "closed period"),
    ):
        with pytest.raises(HistoryError, match=why):
            build(target, files, closed)
        assert not target.exists() and len(list(tmp_path.iterdir())) == 3
    build(target, [good], [])
    with pytest.raises(HistoryError, match="target exists"):
        build(target, [good], [])


def test_the_reader_refuses_other_files_and_cannot_write(made, tmp_path):
    target, receipt, _ = made
    with pytest.raises(HistoryError, match="checksum"):
        CryptoHistory(target, "0" * 64)
    with pytest.raises(HistoryError, match="checksum"):
        CryptoHistory(tmp_path / "absent", receipt.sha256)
    other = tmp_path / "other.sqlite"
    with closing(sqlite3.connect(other)) as db:
        db.execute("CREATE TABLE x(y)")
    with pytest.raises(HistoryError, match="not a crypto history"):
        CryptoHistory(other, hashlib.sha256(other.read_bytes()).hexdigest())
    with CryptoHistory(target, receipt.sha256) as history:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            history._db.execute("DELETE FROM closed")


def test_hourly_candles_with_impossible_times_are_left_out_and_listed(tmp_path):
    rows = [row(0) for _ in range(5)]
    for each, start in zip(rows, (0, 5295, 8895, 14400, 18000), strict=True):
        each[0], each[6] = stamps(T0 + start, 3600)
    rows[1][0] = f"{T0 + 5295}787"
    rows[3][6] = f"{T0 + 14400 - 755}000"
    rows[4][6] = f"{T0 + 18000 + 3600}000"
    early = row(0)
    early[0], early[6] = f"{T0 + 21600}000", f"{T0 + 21700}000"
    item = pack(tmp_path, "AAAUSDT-1", [*rows, early], days=1, seconds=3600)
    kept, odd = parse(item)
    assert [c.start - T0 for c in kept] == [0, 21600]
    grid, end = "starts off the grid", "ends outside its period"
    assert odd == [
        (f"{T0 + 5295}787", grid),
        (f"{T0 + 8895}000", grid),
        (f"{T0 + 14400}000", end),
        (f"{T0 + 18000}000", end),
    ]
    target = tmp_path / "crypto.sqlite"
    receipt = build(target, [item], [])
    assert (receipt.candles, receipt.refused) == (2, 4)
    with closing(sqlite3.connect(target)) as db:
        got = db.execute("SELECT source, received, reason FROM refused").fetchall()
    assert got == [(1, *each) for each in odd]
    rows[1][3] = "0"
    with pytest.raises(HistoryError, match="price order"):
        parse(pack(tmp_path, "AAAUSDT-2", rows, days=1, seconds=3600))


def test_a_request_must_cover_whole_candles(made):
    # A day requested up to 01:00 returned all of it.
    target, receipt, _ = made
    with CryptoHistory(target, receipt.sha256) as history:
        for start, stop in (
            (T0, T0 + 3600),
            (T0 + 1, T0 + DAY),
            (T0, T0 + 3 * DAY + 3600),
            (float(T0), T0 + DAY),
        ):
            with pytest.raises(HistoryError, match="date range"):
                history.candles("AAAUSDT", DAY, start, stop)
            with pytest.raises(HistoryError, match="date range"):
                history.turnover(start, stop)
        with pytest.raises(HistoryError, match="interval"):
            history.candles("AAAUSDT", 60, T0, T0 + DAY)
        with pytest.raises(HistoryError, match="symbol"):
            history.candles("aaa", DAY, T0, T0 + DAY)
        with localcontext() as context:
            context.prec = 2
            assert history.turnover(T0, T0 + 2 * DAY)["AAAUSDT"] == Decimal("101.0")


def test_a_candle_may_end_early(tmp_path):
    short = row(0)
    short[6] = f"{T0 + 7200}000"
    assert len(parse(pack(tmp_path, "AAAUSDT-1", [short, row(1)]))[0]) == 2
