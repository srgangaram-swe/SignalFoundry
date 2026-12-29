"""Read immutable full-session grids and delayed numerical event summaries."""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, FiniteFloat, TypeAdapter

from signal_foundry.boundary import FoundryError, decode, read_file
from signal_foundry.trading.market_time import EASTERN
from signal_foundry.trading.models import Digest, Instant, Record, Symbol
from signal_foundry.trading.policy_lab.plan import MINUTES, Plan

Array = NDArray[np.float64]
HEADER = "date,minute,open,high,low,close,volume"
PRICE = re.compile(r"[0-9]{1,7}(?:\.[0-9]{1,8})?")
VOLUME = re.compile(r"[0-9]{1,15}")
NEWS_LAG = timedelta(minutes=5)
WINDOW = timedelta(hours=24)


class Event(Record):
    """Each ID refers to one source article and one linked stock."""

    key: Digest
    symbol: Symbol
    created: Instant
    updated: Instant
    tone: FiniteFloat | None = Field(ge=-1, le=1, strict=True)

    @property
    def available(self) -> datetime:
        return self.updated + NEWS_LAG


def instant(day: str, minute: int) -> datetime:
    return datetime.combine(date.fromisoformat(day), time(9, 30), EASTERN) + timedelta(
        minutes=minute
    )


def _checked(path: Path, digest: str) -> bytes:
    data = read_file(path)
    if hashlib.sha256(data).hexdigest() != digest:
        raise FoundryError(
            "policy_digest", "A study input changed. Use the pinned panel.", 409
        )
    return data


def _read_series(body: bytes, days: dict[str, int]) -> Array:
    """Missing prices stay NaN. Do not carry a previous day's prices forward."""
    lines = body.decode("ascii").splitlines()
    if not 2 <= len(lines) <= 1 + len(days) * MINUTES or lines[0] != HEADER:
        raise ValueError("Panel header or row budget")
    data = np.full((len(days), MINUTES, 5), np.nan)
    last = -1
    for row in lines[1:]:
        d, offset, *numbers = row.split(",")
        if (
            d not in days
            or not re.fullmatch("[0-9]{1,3}", offset)
            or len(numbers) != 5
            or not all(PRICE.fullmatch(x) for x in numbers[:4])
            or not VOLUME.fullmatch(numbers[-1])
        ):
            raise ValueError("Panel row fields")
        minute = int(offset)
        key = days[d] * MINUTES + minute
        if minute >= MINUTES or key <= last:
            raise ValueError("Panel order or minute")
        last = key
        opening, high, low, close, volume = map(float, numbers)
        if not 0 < low <= min(opening, close) <= max(opening, close) <= high:
            raise ValueError("Panel price range")
        if volume > 0:
            data[days[d], minute] = (opening, high, low, close, volume)
    return data


def inputs(folder: Path, plan: Plan) -> tuple[Array, tuple[Event, ...]]:
    """O(days × symbols × 390) bars and up to 20,000 event associations."""
    days = {d: i for i, d in enumerate(plan.days)}
    try:
        bars = np.stack(
            [
                _read_series(_checked(folder / (s + ".csv"), digest), days)
                for s, digest in zip(plan.symbols, plan.digests, strict=True)
            ],
            axis=1,
        )
        if plan.event_digest is None:
            return bars, ()
        payload = decode(_checked(folder / "events.json", plan.event_digest), 4 << 20)
        events = TypeAdapter(tuple[Event, ...]).validate_python(payload)
        if not 1 <= len(events) <= 20000 or len(set(x.key for x in events)) != len(
            events
        ):
            raise ValueError("Missing or duplicate events")
        lo = instant(plan.days[0], 0) - WINDOW
        hi = instant(plan.days[-1], MINUTES)
        if any(
            x.symbol not in plan.symbols
            or x.created > x.updated
            or not lo <= x.available < hi
            for x in events
        ):
            raise ValueError("Invalid event window")
        return bars, events
    except (ValueError, OverflowError) as exc:
        raise FoundryError(
            "policy_data", "Verify the panel dates, prices, volume and event rows.", 422
        ) from exc


def signals(
    events: tuple[Event, ...], symbols: tuple[str, ...], clock: tuple[datetime, ...]
) -> Array:
    """Half-open lookback (t-24h, t]. Equal availability is allowed after the lag."""
    values = np.zeros((len(clock), len(symbols), 3))
    if not events:
        return values
    data = sorted(events, key=lambda x: x.available)
    index = {s: i for i, s in enumerate(symbols)}
    active = np.zeros((len(symbols), 3))
    lo = hi = 0
    for r, now in enumerate(clock):
        while hi < len(data) and data[hi].available <= now:
            e = data[hi]
            active[index[e.symbol]] += (1, e.tone is not None, e.tone or 0)
            hi += 1
        while lo < hi and data[lo].available <= now - WINDOW:
            e = data[lo]
            active[index[e.symbol]] -= (1, e.tone is not None, e.tone or 0)
            lo += 1
        values[r, :, :2] = np.log1p(active[:, :2])
        values[r, :, 2] = np.where(
            active[:, 1] > 0, active[:, 2] / np.maximum(active[:, 1], 1), 0
        )
    return values
