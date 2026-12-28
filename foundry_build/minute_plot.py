"""Render the preregistered four-session comparison from public aggregates."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE = Path(__file__).resolve().parents[1] / "docs/evidence/intraday"
INK = "#112d44"
MUTED = "#435d70"


def render(source: Path, output: Path) -> None:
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
        raise ValueError("review the caption before plotting another experiment")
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
    sns.set_theme(style="white", context="notebook", font="DejaVu Sans")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 6.3), gridspec_kw={"width_ratios": [1.74, 1]}
    )
    try:
        fig.subplots_adjust(
            left=0.068, right=0.955, top=0.697, bottom=0.32, wspace=0.29
        )
        fig.text(
            0.026,
            0.93,
            "SIGNAL FOUNDRY    /    HISTORICAL SIMULATION    /    DEC 2026",
            color="#11635e",
            size=11,
            weight="bold",
        )
        fig.text(
            0.026,
            0.842,
            "Ridge made larger errors than a zero-return forecast",
            size=23,
            color=INK,
            weight="bold",
        )
        fig.text(
            0.026,
            0.782,
            "Each symbol had 210 held-out forecasts. "
            "No prediction cleared the 30.02 bp entry threshold.",
            size=13,
            color=MUTED,
        )
        palette = sns.blend_palette(["#91c8d7", "#f2f6f9", "#f1b889"], as_cmap=True)
        limit = abs(errors).max().max()
        sns.heatmap(
            errors,
            ax=left,
            annot=True,
            fmt="+.3f",
            cmap=palette,
            cbar=False,
            vmin=-limit,
            vmax=limit,
            linewidths=2,
            linecolor="white",
            annot_kws={"size": 12, "color": INK, "weight": "bold"},
        )
        left.set_title(
            "A   Excess mean absolute error (bp)",
            color=INK,
            size=14,
            weight="bold",
            loc="left",
            pad=14,
        )
        left.tick_params(
            axis="both", labelrotation=0, labelsize=11, colors=INK, length=0
        )
        left.get_xticklabels()[-1].set_weight("bold")
        left.axvline(4, lw=2, color="white")
        sns.barplot(
            x=nets,
            y=symbols,
            orient="h",
            ax=right,
            width=0.52,
            color="#315e82",
            saturation=1,
            errorbar=None,
        )
        right.set_title(
            "B   Enter every window (USD)",
            loc="left",
            weight="bold",
            size=14,
            color=INK,
            pad=14,
        )
        right.set_xlim(min(nets) * 1.15, 0)
        right.tick_params(axis="both", labelsize=11, colors=INK, length=0)
        right.axvline(0, color=INK, lw=2)
        right.grid(axis="x", color="#d4dfe6", linewidth=0.8)
        right.set_axisbelow(True)
        right.set_xlabel("")
        right.set_ylabel("")
        sns.despine(ax=right, left=True, bottom=True)
        for pos, value in enumerate(nets):
            right.text(
                -7,
                pos,
                f"−\u0024{abs(value):.2f}",
                color="white",
                size=12,
                weight="bold",
                ha="right",
                va="center",
            )
        fig.text(
            0.026,
            0.2,
            "A   Negative favors Ridge. Positive favors zero.",
            color=INK,
            size=12,
            weight="bold",
        )
        fig.text(
            0.026,
            0.145,
            "We pooled 60 windows per full day and 30 on Dec 24.",
            size=11,
            color=MUTED,
        )
        fig.text(
            0.612,
            0.2,
            "B   One share per trade, 10 bp per side.",
            color=INK,
            size=12,
            weight="bold",
        )
        fig.text(
            0.612,
            0.145,
            "Ridge held cash and netted $0 on each symbol.",
            size=11,
            color=MUTED,
        )
        fig.text(
            0.026,
            0.047,
            "FirstRate Data minute bars  •  Six training sessions  •  "
            "Four test sessions  •  Deterministic fit  •  No broker orders",
            size=10.8,
            color=MUTED,
        )
        payload = io.BytesIO()
        fig.savefig(payload, format="png", dpi=155, facecolor="white")
        with output.open("xb") as destination:
            destination.write(payload.getbuffer())
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(BASE / "measurements.json", args.output)


if __name__ == "__main__":
    main()
