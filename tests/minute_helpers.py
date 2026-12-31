"""Small rising and reversing markets for deterministic, key-free tests."""

import hashlib
from datetime import timedelta

from signal_foundry.boundary import encode
from signal_foundry.trading.local_data import HEADER, LocalPlan
from signal_foundry.trading.market_time import MINUTE, Session
from signal_foundry.trading.models import Bar

DATES = ("03", "04", "05", "06", "07", "10")
SESSIONS = tuple(
    Session.model_validate(
        {"date": f"2026-08-{day}", "open": "09:30", "close": "10:15"}
    )
    for day in DATES
)
SYMBOLS = ("AAA", "BBB", "CCC")


def bars(offset=0, reverse=True):
    """Only the last holdout date switches direction. No overnight returns."""
    result = []
    for session in SESSIONS:
        for i in range(45):
            level = offset + 120 + (-i if reverse and session == SESSIONS[-1] else i)
            result.append(
                Bar(
                    at=session.opening + i * MINUTE,
                    open=str(level),
                    high=str(level + 1),
                    low=str(level - 1),
                    close=str(level),
                    volume="10",
                )
            )
    return tuple(result)


def inputs(directory):
    hashes = []
    for i, symbol in enumerate(SYMBOLS):
        lines = [HEADER]
        for bar in bars(i):
            time = (bar.at - timedelta(hours=4)).strftime("%Y-%m-%d %H:%M:%S")
            lines.append(
                f"{time},{bar.open},{bar.high},{bar.low},{bar.close},{bar.volume}"
            )
        data = ("\n".join(lines) + "\n").encode()
        (directory / f"{symbol}.csv").write_bytes(data)
        hashes.append(hashlib.sha256(data).hexdigest())
    plan = LocalPlan(
        schema_version="minute-study-1",
        adjustment="raw",
        digests=tuple(hashes),
        symbols=SYMBOLS,
        sessions=SESSIONS,
        start=SESSIONS[0].opening,
        selection_end=SESSIONS[4].opening,
        end=SESSIONS[-1].closing,
        window=3,
    )
    path = directory / "study.json"
    path.write_bytes(encode(plan.wire()))
    return path, plan
