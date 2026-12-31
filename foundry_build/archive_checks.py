"""Check the published reference tables under their original labels.

These checks read static aggregates. They never fit models or open broker accounts.
The old chart renderers remain available with the corresponding original revisions.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from foundry_build.study_examples import Examples
from signal_foundry.boundary import read_file

EVIDENCE = Path(__file__).resolve().parents[1] / "docs/evidence"
BASE = EVIDENCE / "workstation"

LABELS = {
    "historical_mean": "Historical mean",
    "momentum_baseline": "Momentum baseline",
    "random_forest": "Forest, 24 trees",
}


def daily(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_bytes())
    if (
        payload["schema"] != "daily-sensitivity-1"
        or not payload["historical_only"]
        or payload["target_fraction"] != 0.05
    ):
        raise ValueError("Expected historical daily sensitivity evidence")
    rows = []
    holds = {}
    for group in payload["groups"]:
        days = group["rebalance_days"]
        long = group["strategy"] == "long_only_topk"
        title = "Long only" if long else "Long/short"
        if days not in holds:
            holds[days] = group["hold"]
            rows.append((f"{days}d   /   Equal-weight hold", "Hold", holds[days]))
        if (
            group["hold"] != holds[days]
            or group["sessions"] != {5: 1057, 20: 1042}[days]
        ):
            raise ValueError("Inconsistent passive control or calendar")
        for row in group["scores"]:
            model = row["model"]
            label = LABELS.get(model, model.capitalize())
            rows.append((f"{days}d   /   {title}   /   {label}", title, row))
    if len(rows) != 18 or any(r["days_at_target"] for _, _, r in rows):
        raise ValueError("Update the interpretation of the daily comparison")
    return pd.DataFrame(
        [
            dict(
                row=i,
                label=label,
                policy=title,
                net=100 * r["return_net"],
                low=100 * r["worst_day"],
                high=100 * r["best_day"],
            )
            for i, (label, title, r) in enumerate(rows)
        ]
    )


NAMES = ("BAC", "F", "T", "CCL", "PFE", "VZ")


def returns(source: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    payload = json.loads(source.read_bytes())
    if (
        payload["schema"] != "return-reference-1"
        or not payload["historical_only"]
        or (
            payload["starting_usd"],
            payload["one_way_bps"],
            payload["target_pct"],
            payload["shares"],
            payload["order_usd_limit"],
            payload["max_orders"],
        )
        != (500, 10, 5, 1, 100, 100)
    ):
        raise ValueError("Incompatible research settings")
    rows = []
    upper = []
    if [s["symbol"] for s in payload["results"]] != ["AAPL", "MSFT", "SPY", *NAMES]:
        raise ValueError("Incomplete comparison")
    for study in payload["results"]:
        symbol = study["symbol"]
        if (
            study["test_dates"] != [f"2026-12-{d}" for d in range(21, 25)]
            or study["test_minutes"] != 1380
            or study["training_days"] != 6
        ):
            raise ValueError("Unexpected split")
        data = study["results"]
        if (
            len(data) != 5
            or data[0]["round_trips"]
            or any(
                r["net"] > 0
                or r["target_days"]
                or not math.isclose(r["net"], r["gross"] - r["cost"], abs_tol=1e-9)
                for r in data
            )
        ):
            raise ValueError("Revisit interpretation of the archived results")
        if symbol not in NAMES:
            if any(r["round_trips"] for r in data):
                raise ValueError("An excluded instrument traded")
            continue
        upper.append(dict(symbol=symbol, ceiling=max(study["ceiling_usd"]) / 5))
        for j, r in enumerate(data[1:]):
            rows.append(
                dict(
                    symbol=symbol,
                    rule="Momentum" if j % 2 == 0 else "Mean reversion",
                    version="Original" if j < 2 else "Selective",
                    trades=r["round_trips"],
                    pct=r["net"] / 5,
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(upper)


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    gross: Decimal = Field(ge=-100, le=100)
    costs: Decimal = Field(ge=0, le=100)


class _Example(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["synthetic-session-example-v1"]
    opening_usd: Decimal = Field(gt=0, le=1000)
    days: tuple[_Row, _Row, _Row, _Row]


def session(source: Path) -> tuple[list[float], list[float]]:
    """Reject other scenarios so the static annotations cannot silently drift."""
    case = _Example.model_validate(json.loads(source.read_bytes(), parse_float=Decimal))
    equity = case.opening_usd
    net = []
    daily = []
    fees = Decimal(0)
    for row in case.days:
        value = row.gross - row.costs
        if equity + value <= 0:
            raise ValueError("Invalid synthetic balance")
        daily.append(float(100 * value / equity))
        net.append(value)
        fees += row.costs
        equity += value
    total = sum(net, Decimal(0))
    checks = [float(x) for x in (total, total - fees, total - max(net))]
    if (
        case.opening_usd != 500
        or net != [10, Decimal("25.50"), -11, 0]
        or fees != Decimal("1.75")
    ):
        raise ValueError("Recheck the synthetic illustration")
    return daily, checks


DAYS = [f"2026-12-{d}" for d in range(21, 25)]
RULES = {"momentum": "Momentum", "mean_reversion": "Mean reversion"}


def replay(source: Path) -> list[dict[str, Any]]:
    record = json.loads(source.read_bytes())
    rows: list[dict[str, Any]] = record["results"]
    if (
        record["schema"] != "rule-rehearsal-reference-1"
        or record["historical_only"] is not True
        or record["share_count"] != 1
        or record["max_order_usd"] != 100
        or record["max_orders"] != 100
        or record["cost_bps_per_side"] != 10
        or [(r["symbol"], r["rule"]) for r in rows]
        != [(s, r) for s in ("AAPL", "MSFT", "SPY", "BAC", "F", "T") for r in RULES]
        or any(
            list(r["net_by_date"]) != DAYS
            or r["decisions"] != 1260
            or r["open_since"]
            or r["halted"]
            or r["missing"]
            or not math.isclose(sum(r["net_by_date"].values()), r["net"])
            or not math.isclose(r["gross"] - r["costs"], r["net"])
            for r in rows
        )
    ):
        raise ValueError("Check the sample and each daily balance")
    if (
        any(r["closed"] or not r["size_blocks"] or r["net"] for r in rows[:6])
        or any(not r["closed"] or r["net"] >= 0 for r in rows[6:])
        or any(d > 0 for r in rows[6:] for d in r["net_by_date"].values())
        or rows[8]["budget_blocks"] != 98
    ):
        raise ValueError("The caption requires a new interpretation")
    return rows


def minute(source: Path) -> pd.DataFrame:
    """The reference annotations apply only to this dated, no-entry experiment."""
    result = json.loads(source.read_text())
    instruments = result["instruments"]
    if (
        result["schema"] != "minute-reference-1"
        or result["decision"] != "NO_GO"
        or result["test_dates"] != [f"2026-12-{day}" for day in range(21, 25)]
        or [row["symbol"] for row in instruments] != ["AAPL", "MSFT", "SPY"]
        or any(row["trades"] or row["holdout"]["count"] != 210 for row in instruments)
        or result["cost_bps_per_side"] != 10
    ):
        raise ValueError("review the caption and the experiment identity")
    symbols = [row["symbol"] for row in instruments]
    errors = pd.DataFrame(
        [
            [
                *row["daily_excess_mae_bps"],
                row["holdout"]["mae_bps"] - row["holdout"]["zero_mae_bps"],
            ]
            for row in instruments
        ],
        index=symbols,
        columns=["Dec 21", "Dec 22", "Dec 23", "Dec 24", "Pooled"],
    )
    nets = [item["always_enter_net_usd"] for item in instruments]
    if (errors["Pooled"] <= 0).any() or max(nets) >= 0:
        raise ValueError("observations no longer support this interpretation")
    return errors


SERVICE_SHA256 = "42f3b2578ca6a8a76fdc5b7d971e82da0294b6d76087bbd14318ed34de02dee0"


def service(source: Path) -> list[dict[str, Any]]:
    """The captions describe this measurement only. Refuse a stale input."""
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SERVICE_SHA256:
        raise ValueError("review the measurement before comparing service results")
    rows: list[dict[str, Any]] = json.loads(payload)["scenarios"]
    return rows


def boosted(source: Path) -> None:
    """Report all 16 model rows with net totals and adjusted mean differences."""
    data = json.loads(source.read_bytes())
    if (
        data["schema"] != "boosted-comparison-1"
        or data["family_comparisons"] != 30
        or len(data["groups"]) != 2
        or not data["historical_only"]
    ):
        raise ValueError("Wrong daily study")
    order = (
        "ridge",
        "xgboost",
        "catboost",
        "gradient_boosting",
        "extra_trees",
        "random_forest",
        "historical_mean",
        "momentum_baseline",
    )
    for group in data["groups"]:
        if len(group["scores"]) != 8 or group["sessions"] != 1057:
            raise ValueError("Incomplete daily group")
        if {row["model"] for row in group["scores"]} != set(order):
            raise ValueError("Wrong historical model set")
        for row in group["scores"]:
            low, middle, high = row["vs_ridge_bps"]
            if (
                not all(map(math.isfinite, (low, middle, high, row["return_net"])))
                or low > high
            ):
                raise ValueError("Invalid daily contrast")


def rolling(source: Path) -> None:
    data = json.loads(source.read_bytes())
    group = data["cohorts"]["new_names"]
    if (
        data["schema"] != "paired-forecasts-1"
        or not data["historical_only"]
        or len(group["symbols"]) != 10
        or len(group["decisions"]) != 15
    ):
        raise ValueError("Wrong paired forecast study")


def timing(source: Path) -> Examples:
    """The threshold rules did not open trades in this published example."""
    sample = Examples.model_validate_json(read_file(source))
    allowed = {
        "settled.slow",
        "settled.fast",
        "immediate.fast",
        "settled.bounce",
        "settled.rank_time",
        "settled.rank_phase",
    }
    if any(r.trips for r in sample.timing[:15] if r.method not in allowed) or any(
        r.targets for r in sample.timing
    ):
        raise ValueError("The caption requires idle threshold rules and no target hits")
    return sample
