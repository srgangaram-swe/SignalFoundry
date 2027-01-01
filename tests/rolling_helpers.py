"""Create synthetic minute prices in the existing study format. No provider data."""

import hashlib
import math
from datetime import timedelta

from signal_foundry.boundary import encode
from signal_foundry.trading.local_data import HEADER, LocalPlan
from signal_foundry.trading.market_time import MINUTE
from tests.minute_helpers import SESSIONS, SYMBOLS


def panel(directory, *, shock=False, gap=False, flat=False):
    """Four training dates, a 210-minute test session and a shorter final day."""
    sessions = tuple(
        s.model_copy(update={"close": "13:00" if i < 5 else "12:00"})
        for i, s in enumerate(SESSIONS)
    )
    hashes = []
    for col, symbol in enumerate(SYMBOLS):
        csv = [HEADER]
        for day, s in enumerate(sessions):
            for i in range((s.closing - s.opening) // MINUTE):
                if gap and (col, i, day) == (2, 9, 1):
                    continue
                base = 25 + col * 10
                wave = 0 if flat else 0.09 * math.sin((i + 3 * day) / (6 + col))
                # A shock in the lag minute and beyond changes future labels.
                if shock and day == 4 and i >= 20:
                    wave += 0.2 * math.cos(i / 6)
                price = base + wave
                stamp = (s.opening + i * MINUTE - timedelta(hours=4)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                csv.append(
                    f"{stamp},{price:.4f},{price+.02:.4f},{price-.02:.4f},"
                    f"{price:.4f},{2500+(i+col)%17}"
                )
        raw = ("\n".join(csv) + "\n").encode()
        (directory / (symbol + ".csv")).write_bytes(raw)
        hashes.append(hashlib.sha256(raw).hexdigest())
    plan = LocalPlan(
        schema_version="minute-study-1",
        adjustment="raw",
        symbols=SYMBOLS,
        sessions=sessions,
        window=20,
        digests=tuple(hashes),
        start=sessions[0].opening,
        selection_end=sessions[4].opening,
        end=sessions[-1].closing,
    )
    path = directory / "study.json"
    path.write_bytes(encode(plan.wire()))
    return path, plan
