"""Reproduce feed identity and timing issues with invented in-memory responses only."""

import hashlib
from datetime import timedelta
from types import SimpleNamespace

import pytest

from signal_foundry.trading import crypto_feed
from signal_foundry.trading.crypto_feed import Feed, NotReady
from tests.test_crypto_feed import MONDAY, PAIRS, Host


def test_an_old_pair_of_files_does_not_prove_the_coin(tmp_path):
    host = Host()
    folder = tmp_path / "cache"
    expected = Feed(folder, host).decide(PAIRS, MONDAY)
    assert expected[0]["AAAUSDT"] > 0

    # The old reader could have saved another coin's genuine ZIP with its own hash.
    # A matching digest cannot establish which daily table we received.
    anchor = MONDAY - timedelta(days=29)
    path = folder / f"AAAUSDT-1d-{anchor}.zip"
    assert path.is_file()
    body = host.body("CCCUSDT", anchor)
    path.write_bytes(body)
    path.with_suffix(".sha256").write_text(hashlib.sha256(body).hexdigest())
    host.asked.clear()
    try:
        observed = Feed(folder, host).decide(PAIRS, MONDAY)
    except NotReady:
        return
    assert observed == expected, "a misnamed old archive changed the weekly decision"
    assert host.asked, "a repaired cache needs independent evidence"


@pytest.mark.parametrize("wait", [40.0, 41.0])
def test_a_slow_checksum_can_consume_the_entire_budget(tmp_path, monkeypatch, wait):
    host = Host()
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        crypto_feed, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )

    def fetch(path):
        body = host(path)
        clock.now += wait
        return body

    with pytest.raises(NotReady):
        Feed(tmp_path / "slow", fetch, budget=40).decide(PAIRS, MONDAY)
    assert len(host.asked) == 1
    assert host.asked[0].endswith(".zip.CHECKSUM")


@pytest.mark.parametrize("bad", [b"no digest", b"0" * 64 + b"  wrong.zip\n"])
def test_reject_bad_metadata_before_requesting_the_body(tmp_path, bad):
    calls = []

    def fetch(path):
        calls.append(path)
        return bad

    with pytest.raises(NotReady):
        Feed(tmp_path / "bad", fetch).decide(PAIRS, MONDAY)
    assert len(calls) == 1 and calls[0].endswith(".CHECKSUM")


def test_corrupt_digest_is_a_typed_incomplete_read(tmp_path):
    folder = tmp_path / "unreadable"
    host = Host()
    folder.mkdir(mode=0o700)
    last = MONDAY - timedelta(days=1)
    path = folder / f"BTCUSDT-1d-{last}.zip"
    path.write_bytes(host.body("BTCUSDT", last))
    path.with_suffix(".sha256").write_bytes(b"\xff" * 64)
    try:
        result = Feed(folder, host).decide(PAIRS, MONDAY)
    except NotReady:
        return
    assert host.asked
    assert result[0]["AAAUSDT"] > 0
