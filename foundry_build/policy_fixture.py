"""Write a small, clearly synthetic panel for the offline policy comparison."""

from __future__ import annotations

import argparse
import hashlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from signal_foundry.boundary import encode
from signal_foundry.trading.policy_lab.panel import HEADER, Event, instant
from signal_foundry.trading.policy_lab.plan import MINUTES, SEED, Backend, Plan

NAMES = ("DEMOA", "DEMOB", "DEMOC", "DEMOD", "DEMOE")


def _save(path: Path, body: bytes) -> str:
    with path.open("xb") as stream:
        stream.write(body)
    return hashlib.sha256(body).hexdigest()


def _series(days: tuple[str, ...], label: int, *, opening: bool) -> bytes:
    """Deliberately persistent synthetic drift checks the selection path."""
    rng = np.random.default_rng([SEED, label])
    rows = [HEADER]
    for day in days:
        price = 12.0 + 9 * label
        drift = np.repeat(rng.choice([-1.0, 0.0, 1.0], 10), 40)[:MINUTES]
        noise = rng.normal(size=MINUTES)
        for i, change in enumerate((2.4 * drift + 5 * noise) / 10000):
            close = price * (1 + change)
            high, low = max(close, price) + 0.01, min(close, price) - 0.01
            volume = 100 + int(abs(noise[i]) * 1000)
            if opening:
                volume *= 12
            rows.append(
                f"{day},{i},{price:.6f},{high:.6f},{low:.6f},{close:.6f},{volume}"
            )
            price = close
    return ("\n".join(rows) + "\n").encode("ascii")


def make_fixture(
    folder: Path,
    *,
    backend: Backend = "histogram",
    test_days: int = 2,
    news: bool = True,
    opening: bool = False,
    technical: bool = False,
    pace: bool = False,
) -> Path:
    """Produce a private, self-contained demonstration. Never overwrite a run."""
    if (opening and technical) or (pace and (technical or opening)):
        raise ValueError("Select one single-trade comparison per panel")
    if pace:
        news = False
    start = date(2025, 3, 3)
    days = tuple(
        d.isoformat()
        for i in range(35)
        if (d := start + timedelta(days=i)).weekday() < 5
    )[: (20 if opening or technical or pace else 8) + test_days]
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    prices = tuple(
        _save(folder / f"{name}.csv", _series(days, i, opening=opening))
        for i, name in enumerate(NAMES)
    )
    digest = None
    if news:
        events = []
        for i, day in enumerate(days):
            stamp = instant(day, 10)
            item = Event(
                key=hashlib.sha256(day.encode()).hexdigest(),
                symbol=NAMES[i % len(NAMES)],
                created=stamp,
                updated=stamp + timedelta(minutes=i),
                tone=(None, -0.8, 0.6)[i % 3],
            )
            events.append(item.wire())
        digest = _save(folder / "events.json", encode(events))
    plan = Plan(
        version=(
            "selection-technical-1"
            if technical
            else "selection-opening-1" if opening else "selection-execution-1"
        ),
        source="fixture",
        backend=backend,
        symbols=NAMES,
        digests=prices,
        days=days,
        test_days=test_days,
        event_digest=digest,
        event_model="fixture" if news else None,
    )
    destination = folder / "study.json"
    _save(destination, encode(plan.wire()))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--technical", action="store_true", help="Compare indicators on the first hour"
    )
    variant.add_argument(
        "--opening", action="store_true", help="Include the longer opening study"
    )
    variant.add_argument(
        "--pace", action="store_true", help="Make twenty prior days without events"
    )
    parser.add_argument(
        "--xgboost", action="store_true", help="Use the locked XGBoost backend"
    )
    parser.add_argument("--test-days", type=int, choices=range(1, 6), default=2)
    args = parser.parse_args()
    print(
        make_fixture(
            args.destination,
            opening=args.opening,
            technical=args.technical,
            pace=args.pace,
            test_days=args.test_days,
            backend="xgboost" if args.xgboost else "histogram",
        )
    )
