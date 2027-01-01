"""Repair a price file without revising a day already used in a decision."""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import timedelta

import pytest

from signal_foundry.trading.crypto_feed import Feed, NotReady
from tests.test_crypto_feed import MONDAY, PAIRS, Host


class MutableHost(Host):
    revised = None

    def body(self, pair, day):
        payload = super().body(pair, day)
        if (pair, day) != self.revised:
            return payload
        with zipfile.ZipFile(io.BytesIO(payload)) as original:
            (name,) = original.namelist()
            fields = original.read(name).split(b",")
        fields[1:5] = [b"999"] * 4
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as output:
            output.writestr(zipfile.ZipInfo(name), b",".join(fields))
        return buffer.getvalue()


def _pair(tmp_path, lost, coin="AAAUSDT"):
    client = MutableHost()
    folder = tmp_path / "prices"
    prices = Feed(folder, client)
    # The same day appears in both windows. It anchors the next 28-day comparison.
    next_week = MONDAY + timedelta(days=7)
    anchor = next_week - timedelta(days=29)
    first = prices.decide(PAIRS, MONDAY)
    archive = folder / f"{coin}-1d-{anchor}.zip"
    note = archive.with_suffix(".sha256")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert note.read_text("ascii") == digest
    gone, kept = (archive, note) if lost == "body" else (note, archive)
    before = kept.read_bytes()
    gone.unlink()
    return client, folder, first, next_week, anchor, gone, kept, before


@pytest.mark.parametrize("lost", ["body", "digest"])
def test_refetch_same_input_when_one_piece_is_missing(tmp_path, lost):
    host, folder, first, _, _, gone, kept, previous = _pair(tmp_path, lost)
    assert Feed(folder, host).decide(PAIRS, MONDAY) == first
    assert kept.read_bytes() == previous and gone.is_file()


@pytest.mark.parametrize("lost", ["body", "digest"])
@pytest.mark.parametrize("coin", ["BTCUSDT", "AAAUSDT"])
@pytest.mark.parametrize("revision", ["no_trades", "changed_price"])
def test_revised_download_cannot_replace_known_evidence(tmp_path, lost, coin, revision):
    host, folder, _, next_week, anchor, gone, kept, previous = _pair(
        tmp_path, lost, coin
    )
    # The same URL now returns a different, self-consistent archive and checksum.
    if revision == "no_trades":
        host.quiet.add((coin, anchor))
    else:
        host.revised = (coin, anchor)
    held = False
    try:
        Feed(folder, host).decide(PAIRS, next_week)
    except NotReady:
        held = True
    intact = kept.is_file() and kept.read_bytes() == previous
    assert intact and held, f"original retained={intact}, revision stopped={held}"
    host.quiet.clear()
    host.revised = None
    assert Feed(folder, host).decide(PAIRS, next_week)
    assert gone.is_file() and kept.read_bytes() == previous


@pytest.mark.parametrize("lost", ["body", "digest"])
def test_known_day_is_not_a_new_historical_gap(tmp_path, lost):
    host, folder, _, next_week, anchor, _, kept, before = _pair(tmp_path, lost)
    host.absent.add(("AAAUSDT", anchor))
    with pytest.raises(NotReady):
        Feed(folder, host).decide(PAIRS, next_week, patient=False)
    assert kept.read_bytes() == before


def test_genuine_absence_remains_a_gap(tmp_path):
    host = Host()
    day = MONDAY - timedelta(days=29)
    host.absent.add(("AAAUSDT", day))
    _, proof = Feed(tmp_path / "prices", host).decide(PAIRS, MONDAY, patient=False)
    assert proof.endswith(f"; AAAUSDT {day}")


@pytest.mark.parametrize("coin", ["BTCUSDT", "AAAUSDT"])
def test_positive_revisions_really_can_change_the_decision(tmp_path, coin):
    # Independent caches show why a changed but valid archive matters.
    host = MutableHost()
    day = MONDAY + timedelta(days=7)
    first, original = Feed(tmp_path / "first", host).decide(PAIRS, day)
    host.revised = (coin, day - timedelta(days=29))
    second, changed = Feed(tmp_path / "second", host).decide(PAIRS, day)
    assert first != second and original != changed
