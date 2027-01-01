"""A published archive with a valid checksum can still have an unusable candle."""

from __future__ import annotations

import io
import time
import zipfile
from datetime import timedelta

import pytest

from signal_foundry.trading.crypto_feed import Feed, NotReady
from tests.test_crypto_feed import MONDAY, Host


class Publication(Host):
    problem = ""

    def body(self, pair, day):
        original = super().body(pair, day)
        if self.problem == "":
            return original
        with zipfile.ZipFile(io.BytesIO(original)) as valid:
            (name,) = valid.namelist()
            record = valid.read(name)
        if self.problem == "truncated":
            record = record.rsplit(b",", 1)[0]
        elif self.problem == "empty":
            record = b""
        elif self.problem == "prior-day":
            with zipfile.ZipFile(
                io.BytesIO(super().body(pair, day - timedelta(days=1)))
            ) as other:
                record = other.read(other.namelist()[0])
        else:
            raise AssertionError("unknown fixture")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as out:
            out.writestr(zipfile.ZipInfo(name), record)
        return buffer.getvalue()


@pytest.mark.parametrize("problem", ["empty", "truncated", "prior-day"])
def test_first_rejected_publication_does_not_pin_an_invalid_day(tmp_path, problem):
    # The host corrects a bad file before the first decision has succeeded.
    source = Publication()
    source.problem = problem
    day = MONDAY - timedelta(days=1)
    cache = tmp_path / "prices"

    def read():
        return Feed(cache, source)._close("BTCUSDT", day, time.monotonic() + 30)

    with pytest.raises(NotReady):
        read()
    source.asked.clear()
    source.problem = ""
    try:
        close, proof = read()
    except NotReady:
        pytest.fail(f"Could not recover. Requests after restart = {len(source.asked)}")
    assert close is not None and len(proof) == 64
    assert len(source.asked) == 2
    source.asked.clear()
    assert read() == (close, proof)
    assert not source.asked


def test_verified_pair_still_works_during_a_host_outage(tmp_path):
    source = Publication()
    day = MONDAY - timedelta(days=1)
    cache = tmp_path / "prices"
    before = Feed(cache, source)._close("BTCUSDT", day, time.monotonic() + 30)
    source.asked.clear()
    source.absent.add(("BTCUSDT", day))
    assert Feed(cache, source)._close("BTCUSDT", day, time.monotonic() + 30) == before
    assert not source.asked
