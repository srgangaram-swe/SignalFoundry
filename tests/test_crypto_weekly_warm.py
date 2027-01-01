"""The Sunday cache check must distinguish an incomplete Bitcoin history."""

from datetime import timedelta

import pytest

from signal_foundry.trading.crypto_feed import Feed, NotReady
from tests.test_crypto_feed import MONDAY, PAIRS, Host


@pytest.mark.parametrize("failure", ["unpublished", "checksum", "none"])
def test_warm_reports_incomplete_required_history(tmp_path, failure):
    host = Host()
    folder = tmp_path / "cache"
    feed = Feed(folder, host)
    day = MONDAY - timedelta(days=29)
    if failure == "unpublished":
        host.absent.add(("BTCUSDT", day))
    if failure == "checksum":
        assert feed.warm(PAIRS, MONDAY)
        path = folder / f"BTCUSDT-1d-{day}.sha256"
        path.write_text("0" * 64)
    ready = feed.warm(PAIRS, MONDAY)
    if failure == "none":
        assert ready
        assert feed.decide(PAIRS, MONDAY)[0]["AAAUSDT"] > 0
        return
    with pytest.raises(NotReady):
        feed.decide(PAIRS, MONDAY)
    assert (
        not ready
    ), "Sunday called the cache ready with a mandatory file absent or wrong"
