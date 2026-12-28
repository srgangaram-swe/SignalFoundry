"""Render daily and four-session rule results from public aggregates only."""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE = Path(__file__).resolve().parents[1] / "docs/evidence/rehearsal"
INK = "#122c42"
MUTED = "#415b70"
DAYS = [f"2026-12-{d}" for d in range(21, 25)]
RULES = {"momentum": "Momentum", "mean_reversion": "Mean reversion"}


def _observations(source: Path) -> list[dict[str, Any]]:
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
        raise ValueError("Check the sample and each daily balance before plotting")
    if (
        any(r["closed"] or not r["size_blocks"] or r["net"] for r in rows[:6])
        or any(not r["closed"] or r["net"] >= 0 for r in rows[6:])
        or any(d > 0 for r in rows[6:] for d in r["net_by_date"].values())
        or rows[8]["budget_blocks"] != 98
    ):
        raise ValueError("The caption requires a new interpretation")
    return rows


def render(source: Path, output: Path) -> None:
    """Never overwrite an existing figure or label an unrelated experiment."""
    rows = _observations(source)
    active = rows[6:]
    labels = [r["symbol"] + "  /  " + RULES[r["rule"]] for r in active]
    daily = pd.DataFrame(
        [list(r["net_by_date"].values()) for r in active],
        columns=[f"Dec {d}" for d in range(21, 25)],
        index=labels,
    )
    total = pd.DataFrame(
        [[r["gross"], -r["costs"], r["net"]] for r in active],
        columns=["Gross", "Costs", "Net"],
        index=labels,
    )
    sns.set_theme(style="white", context="notebook", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.5), width_ratios=(4, 3))
    try:
        fig.subplots_adjust(
            left=0.197, right=0.964, top=0.72, bottom=0.315, wspace=0.09
        )
        fig.text(
            0.033,
            0.935,
            "SIGNAL FOUNDRY    /    HISTORICAL SIMULATION    /    DECEMBER 2026",
            color="#08665c",
            size=11,
            weight="bold",
        )
        fig.text(
            0.033,
            0.855,
            "Every rule that traded finished behind cash",
            size=23,
            weight="bold",
            color=INK,
        )
        fig.text(
            0.033,
            0.799,
            f"{sum(r['closed'] for r in active)} simulated round trips "
            "across six separate runs. "
            "One share per position, 10 basis points per side. Cash earned $0.",
            size=12.5,
            color=MUTED,
        )
        palette = sns.blend_palette(["#eda77c", "#f6f9fc", "#91cdd5"], as_cmap=True)
        for i, (table, title) in enumerate(
            ((daily, "Daily net result (USD)"), (total, "Four-day result (USD)"))
        ):
            ax = axes[i]
            # One common scale. The numbers retain the sign without color.
            sns.heatmap(
                table,
                annot=True,
                fmt=".2f",
                ax=ax,
                vmin=-5,
                vmax=5,
                cmap=palette,
                cbar=False,
                linewidths=2,
                linecolor="white",
                yticklabels=i == 0,
                annot_kws={"color": INK, "size": 13, "weight": "bold"},
            )
            ax.tick_params(labelsize=12, colors=INK, length=0, labelrotation=0)
            ax.set_title(title, loc="left", color=INK, weight="bold", pad=12, size=14)
            if i:
                ax.get_xticklabels()[-1].set_weight("bold")
        fig.text(
            0.033,
            0.20,
            "What stopped the other trades?",
            color=INK,
            weight="bold",
            size=13,
        )
        fig.text(
            0.033,
            0.147,
            "AAPL, MSFT and SPY each exceeded the $100 order cap. "
            f"Size blocked {sum(r['size_blocks'] for r in rows[:6])} "
            "entry minutes across both rules. None filled.",
            color=MUTED,
            size=11.5,
        )
        fig.text(
            0.033,
            0.101,
            "F momentum used all 100 order slots. The budget blocked 98 more "
            "entry minutes. Dec 24 was a half-day.",
            color=MUTED,
            size=11.5,
        )
        fig.text(
            0.033,
            0.033,
            "FirstRate Data minute bars   /   1,260 decisions per run   /   "
            "Same four dates per run   /   Totals before rounding   /   "
            "No broker orders",
            color=MUTED,
            size=10.5,
        )
        payload = io.BytesIO()
        fig.savefig(payload, format="png", dpi=132, facecolor="white")
        with output.open("xb") as stream:
            stream.write(payload.getbuffer())
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(BASE / "measurements.json", parser.parse_args().output)


if __name__ == "__main__":
    main()
