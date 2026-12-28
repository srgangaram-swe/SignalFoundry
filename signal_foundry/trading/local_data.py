"""Read only operator-selected, hash-pinned minute CSVs. No network or broker."""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from signal_foundry.boundary import FoundryError, decode, private_directory, read_file
from signal_foundry.trading.market_time import EASTERN, Session, complete_days
from signal_foundry.trading.models import Bar, Digest, StudyPlan

HEADER = "timestamp,open,high,low,close,volume"


class LocalPlan(StudyPlan):
    """Each SHA-256 in order binds the corresponding SYMBOL.csv beside the plan."""

    schema_version: Literal["minute-study-1"]
    source: Literal["local_csv"] = "local_csv"
    adjustment: Literal["raw", "split_adjusted"]
    digests: tuple[Digest, ...] = Field(min_length=3, max_length=5)
    sessions: tuple[Session, ...] = Field(min_length=5, max_length=366)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if len(self.digests) != len(self.symbols) or len(set(self.digests)) != len(
            self.digests
        ):
            raise ValueError("Provide a distinct input file for each instrument")
        days = [s.day for s in self.sessions]
        if (
            days != sorted(set(days))
            or self.sessions[0].opening != self.start
            or self.sessions[-1].closing != self.end
        ):
            raise ValueError("Supply the full, ordered regular-session calendar")
        complete_days(self, self.sessions)
        return self


def load_plan(path: Path) -> LocalPlan:
    private_directory(path.parent)
    return LocalPlan.model_validate(decode(read_file(path, 65536), 65536))


def local_bars(
    directory: Path, plan: LocalPlan, symbol: str
) -> tuple[str, tuple[Bar, ...]]:
    """Validate the original bytes before parsing. Never guess the exchange zone.

    Accept unquoted UTF-8 CSV, 4 MiB and 100,000 lines per file. Keep at most
    20,000 scheduled regular minutes per instrument. Scheduled dates come from
    the frozen calendar, including half-days. Extended hours stay outside the fit.
    """
    if symbol not in plan.symbols:
        raise FoundryError("study_symbol", "Unregistered instrument.")
    data = read_file(directory / (symbol + ".csv"))
    digest = hashlib.sha256(data).hexdigest()
    if digest != plan.digests[plan.symbols.index(symbol)]:
        raise FoundryError(
            "study_digest", "Minute file changed. Check the frozen input."
        )
    bounds = {s.day: (s.opening, s.closing) for s in plan.sessions}
    if not 1 <= data.count(b"\n") <= 100000:
        raise FoundryError(
            "study_rows", "Minute file exceeds its line budget or is empty."
        )
    bars: list[Bar] = []
    try:
        lines = io.StringIO(data.decode("utf-8-sig"), newline=None)
        if lines.readline(257).rstrip("\n") != HEADER:
            raise ValueError("header")
        previous = ""
        for index, raw in enumerate(lines, start=2):
            line = raw.removesuffix("\n")
            if index > 100_000 or len(line) > 256:
                raise ValueError("line")
            stamp, opening, high, low, close, volume = line.split(",")
            instant = datetime.fromisoformat(stamp)
            if stamp != instant.strftime("%Y-%m-%d %H:%M:00") or stamp <= previous:
                raise ValueError("time")
            previous = stamp
            at = instant.replace(tzinfo=EASTERN).astimezone(UTC)
            session = bounds.get(stamp[:10])
            if session and session[0] <= at < session[1]:
                if len(bars) >= 20000:
                    raise FoundryError(
                        "study_capacity", "More than 20,000 regular minutes."
                    )
                bars.append(
                    Bar.model_validate(
                        {
                            "at": at,
                            "open": opening,
                            "high": high,
                            "low": low,
                            "close": close,
                            "volume": volume,
                        }
                    )
                )
    except (ValueError, OverflowError) as exc:
        raise FoundryError(
            "study_csv", "Invalid timestamp, order or OHLCV row in " + symbol + "."
        ) from exc
    return digest, tuple(bars)
