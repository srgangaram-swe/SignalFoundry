"""Invented files and an invented host."""

import hashlib
import io
import zipfile
from datetime import UTC, date, datetime, timedelta

import pytest

from signal_foundry.trading import crypto_feed
from signal_foundry.trading.crypto_feed import Feed, NotReady, download

MONDAY = date(2027, 1, 11)
PAIRS = ("AAAUSDT", "CCCUSDT")


class Host:
    """Serves daily files. AAA rises, CCC falls."""

    def __init__(self):
        self.asked, self.absent, self.quiet, self.wrong = [], set(), set(), set()
        self.renamed = None

    def body(self, pair, day):
        n = (day - date(2026, 10, 1)).days
        price = 100 + n + 3 * (n % 2) if pair != "CCCUSDT" else 300 - n
        start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
        volume = 0 if (pair, day) in self.quiet else 5
        row = f"{start}000,{price},{price},{price},{price},{volume},{start + 86399}999"
        row += ",50,7,0,0,0"
        file = io.BytesIO()
        with zipfile.ZipFile(file, "w") as archive:
            archive.writestr(
                zipfile.ZipInfo(f"{self.renamed or pair}-1d-{day}.csv"), row
            )
        return file.getvalue()

    def __call__(self, path):
        self.asked.append(path)
        name = path.rsplit("/", 1)[1]
        pair, rest = name.split("-1d-")
        day = date.fromisoformat(rest[:10])
        if (pair, day) in self.absent:
            return None
        body = self.body(pair, day)
        if name.endswith(".CHECKSUM"):
            digest = hashlib.sha256(body).hexdigest()
            return (digest + "  " + name.removesuffix(".CHECKSUM") + "\n").encode()
        return body + b"x" if (pair, day) in self.wrong else body


@pytest.fixture
def host():
    return Host()


@pytest.fixture
def feed(tmp_path, host):
    return Feed(tmp_path / "prices", host)


def test_it_decides_from_checked_files_and_keeps_them(feed, host):
    shares, evidence = feed.decide(PAIRS, MONDAY)
    assert 0 < shares["AAAUSDT"] <= 0.1 and shares["CCCUSDT"] == 0
    assert len(host.asked) == 3 * 91 * 2
    host.asked.clear()
    assert feed.decide(PAIRS, MONDAY) == (shares, evidence) and host.asked == []


@pytest.mark.parametrize("pair", ["BTCUSDT", "AAAUSDT", "CCCUSDT"])
def test_it_waits_for_the_last_day_of_every_coin(feed, host, pair):
    host.absent.add((pair, MONDAY - timedelta(days=1)))
    with pytest.raises(NotReady):
        feed.decide(PAIRS, MONDAY)
    host.absent.clear()
    assert feed.decide(PAIRS, MONDAY)


def test_an_old_gap_is_a_gap_except_for_bitcoin(feed, host):
    old = MONDAY - timedelta(days=60)
    host.absent.add(("AAAUSDT", old))
    host.quiet.add(("CCCUSDT", old))
    with pytest.raises(NotReady):  # In the morning it may only be late.
        feed.decide(PAIRS, MONDAY, patient=True)
    shares, evidence = feed.decide(PAIRS, MONDAY)
    assert shares["AAAUSDT"] > 0 and evidence.endswith(f"; AAAUSDT {old}")
    host.absent.add(("BTCUSDT", MONDAY - timedelta(days=5)))
    # Bitcoin's own file was kept by the first decision, so use a fresh folder.
    again = Feed(feed._folder.parent / "other", host)
    with pytest.raises(NotReady):
        again.decide(PAIRS, MONDAY)


def test_a_damaged_file_is_never_kept(feed, host):
    bad = ("AAAUSDT", MONDAY - timedelta(days=1))
    host.wrong.add(bad)
    with pytest.raises(NotReady):
        feed.decide(PAIRS, MONDAY)
    host.wrong.clear()
    assert feed.decide(PAIRS, MONDAY)
    kept = next(feed._folder.glob(f"AAAUSDT-1d-{bad[1]}.zip"))
    kept.write_bytes(b"changed")
    with pytest.raises(NotReady):
        feed.decide(PAIRS, MONDAY)


def test_a_file_without_its_checksum_or_body_waits(tmp_path, host):
    def half(path):
        return host(path) if path.endswith(".CHECKSUM") else None

    with pytest.raises(NotReady):
        Feed(tmp_path / "a", half).decide(PAIRS, MONDAY)
    with pytest.raises(NotReady):
        Feed(tmp_path / "b", lambda path: b"no digest").decide(PAIRS, MONDAY)


def test_another_coins_file_is_refused(feed, host):
    host.renamed = "XYZUSDT"
    with pytest.raises(NotReady):
        feed.decide(PAIRS, MONDAY)
    host.renamed = None
    assert feed.decide(PAIRS, MONDAY)

    def swapped(path):
        reply = host(path)
        return reply.replace(b"AAA", b"XYZ") if b"  AAA" in reply[:80] else reply

    with pytest.raises(NotReady):
        Feed(feed._folder.parent / "swapped", swapped).decide(PAIRS, MONDAY)
    assert not crypto_feed._holds(b"not a zip", "x")


def test_a_lost_file_is_fetched_again_and_a_day_without_trades_stops_bitcoin(
    feed, host
):
    before = feed.decide(PAIRS, MONDAY)
    next(feed._folder.glob("AAAUSDT*.zip")).unlink()
    assert feed.decide(PAIRS, MONDAY) == before
    host.quiet.add(("BTCUSDT", MONDAY - timedelta(days=9)))
    with pytest.raises(NotReady):
        Feed(feed._folder.parent / "quiet", host).decide(PAIRS, MONDAY)


def test_a_kept_file_must_still_be_the_right_coin(feed, host):
    feed.decide(PAIRS, MONDAY)
    kept = next(feed._folder.glob("AAAUSDT-1d-2027-01-10.zip"))
    other = next(feed._folder.glob("CCCUSDT-1d-2027-01-10.zip"))
    kept.write_bytes(other.read_bytes())
    digest = hashlib.sha256(other.read_bytes()).hexdigest()
    kept.with_suffix(".sha256").write_text(digest)
    with pytest.raises(NotReady):
        feed.decide(PAIRS, MONDAY)


def test_warming_fetches_all_but_the_last_day(tmp_path, feed, host):
    assert not Feed(tmp_path / "slow", host, budget=-1).warm(PAIRS, MONDAY)
    assert feed.warm(PAIRS, MONDAY) and len(host.asked) == 3 * 90 * 2
    host.asked.clear()
    assert feed.decide(PAIRS, MONDAY) and len(host.asked) == 3 * 2


def test_it_stops_when_its_time_is_up_and_goes_on_later(tmp_path, host):
    feed = Feed(tmp_path / "prices", host, budget=-1)
    with pytest.raises(NotReady):
        feed.decide(PAIRS, MONDAY)
    assert Feed(tmp_path / "prices", host).decide(PAIRS, MONDAY)


@pytest.mark.parametrize(
    ("pairs", "day"),
    [
        (PAIRS, MONDAY + timedelta(days=1)),
        (("AAAUSDT", "AAAUSDT"), MONDAY),
        (("AAAUSDT", "BTCUSDT"), MONDAY),
    ],
)
def test_it_refuses_other_days_and_lists(feed, pairs, day):
    with pytest.raises(ValueError):
        feed.decide(pairs, day)


def test_bitcoin_alone_is_decided_on_any_day(feed, host, monkeypatch):
    thursday = MONDAY + timedelta(days=3)
    shares, evidence = feed.decide(("BTCUSDT",), thursday)
    assert shares == {"BTCUSDT": 1.0} and len(evidence) == 64
    assert len(host.asked) == 91 * 2 and "2027-01-13" in host.asked[0]
    seen = []  # How many days it says have passed since Sunday.
    share = crypto_feed.bitcoin_share
    monkeypatch.setattr(
        crypto_feed, "bitcoin_share", lambda c, n: seen.append(n) or share(c, n)
    )
    for days in range(4):
        feed.decide(("BTCUSDT",), MONDAY + timedelta(days=days))
    assert seen == [0, 1, 2, 3]
    host.absent.add(("BTCUSDT", MONDAY + timedelta(days=3)))
    with pytest.raises(NotReady):
        feed.decide(("BTCUSDT",), thursday + timedelta(days=1))


class Web:
    """Stands in for one HTTPS connection."""

    def __init__(self, replies):
        self.replies, self.asked = list(replies), []

    def __call__(self, name, timeout, context):
        assert name == "data.binance.vision" and context.check_hostname
        return self

    def request(self, method, path, headers):
        assert method == "GET" and set(headers) == {"User-Agent"}
        self.asked.append(path)

    def getresponse(self):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        self.status, self.content = reply
        return self

    def read(self, most):
        return self.content[:most]

    def close(self):
        pass


def test_the_download_accepts_only_plain_answers(monkeypatch):
    def fetch(*replies):
        web = Web(replies)
        monkeypatch.setattr(crypto_feed.http.client, "HTTPSConnection", web)
        return list(download([f"/{n}" for n in range(len(replies))]))

    assert fetch((200, b"a"), (404, b"gone"), (200, b"b")) == [b"a", None, b"b"]
    for bad in ((302, b""), (500, b""), (200, b"x" * ((1 << 20) + 1)), OSError()):
        with pytest.raises(NotReady):
            fetch(bad)
    monkeypatch.setattr(
        crypto_feed.http.client, "HTTPSConnection", Web([(200, b"one")])
    )
    assert crypto_feed._get("/one") == b"one"


def test_closes_need_every_day(tmp_path):
    host = Host()
    feed = Feed(tmp_path.resolve() / "prices", host)
    last = MONDAY - timedelta(days=1)
    found = feed.closes("BTCUSDT", last, 3)
    days = [(last - timedelta(days=n) - date(2026, 10, 1)).days for n in (2, 1, 0)]
    assert found == [100.0 + n + 3 * (n % 2) for n in days]
    host.quiet.add(("AAAUSDT", last))
    with pytest.raises(NotReady, match="not published"):
        feed.closes("AAAUSDT", last, 3)
