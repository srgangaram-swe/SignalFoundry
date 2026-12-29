"""Render verified, aggregate historical diagnostics. No prices or account data."""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE = Path(__file__).resolve().parents[1] / "docs/evidence/workstation"
NAMES = ("BAC", "F", "T", "CCL", "PFE", "VZ")
INK = "#142d43"
GRAY = "#40586b"
BLUE = "#305e94"
GREEN = "#00786a"


def observations(source: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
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
            raise ValueError("Revisit interpretation before rendering")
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


def render(source: Path, output: Path) -> None:
    rows, upper = observations(source)
    sns.set_theme(context="notebook", style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 7.6))
    try:
        fig.subplots_adjust(
            left=0.066, right=0.965, top=0.737, bottom=0.252, wspace=0.28
        )
        fig.text(
            0.034,
            0.94,
            "SIGNAL FOUNDRY     /     INTRADAY RESEARCH     /     DEC 21–24, 2026",
            fontsize=11,
            color=GREEN,
            weight="bold",
        )
        fig.text(
            0.034,
            0.866,
            "Fewer trades cut losses. Cash still finished ahead.",
            fontsize=24,
            color=INK,
            weight="bold",
        )
        counts = rows.groupby("version")["trades"].sum()
        fig.text(
            0.034,
            0.808,
            f"{counts['Original']} original and {counts['Selective']} selective "
            "round trips across separate runs. "
            "Each starts with $500 and trades at most one share at a time.",
            fontsize=12,
            color=GRAY,
        )
        for ax, title in zip(axes[:2], ("Momentum", "Mean reversion"), strict=True):
            sns.barplot(
                data=rows[rows["rule"] == title],
                x="pct",
                y="symbol",
                order=list(NAMES),
                hue="version",
                hue_order=["Original", "Selective"],
                palette=[BLUE, GREEN],
                saturation=1,
                errorbar=None,
                ax=ax,
                legend=False,
            )
            ax.set(xlabel="Four-session net return (%)", ylabel="", xlim=(-1.1, 0.06))
            ax.axvline(0, color=INK, lw=1)
            ax.set_title(title, loc="left", weight="bold", pad=10, color=INK)
            for container in ax.containers:
                ax.bar_label(
                    container,
                    labels=[
                        "idle" if v == 0 else f"{v:.3f}" for v in container.datavalues
                    ],
                    padding=4,
                    fontsize=9,
                    color=INK,
                )
        sns.barplot(
            data=upper,
            x="ceiling",
            y="symbol",
            order=list(NAMES),
            color="#ad571e",
            saturation=1,
            errorbar=None,
            ax=axes[2],
        )
        ax = axes[2]
        ax.set_title(
            "Best possible day before costs",
            loc="left",
            weight="bold",
            pad=10,
            color=INK,
        )
        ax.set(xlabel="Upper bound (% of initial $500)", ylabel="", xlim=(0, 5.4))
        ax.axvline(5, color=INK, ls="--", lw=1.6)
        ax.text(
            4.79,
            2.5,
            "5% daily goal",
            rotation=90,
            va="center",
            ha="right",
            color=INK,
            weight="bold",
        )
        ax.bar_label(ax.containers[0], fmt="%.2f", padding=5, color=INK)
        for ax in axes:
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="both", colors=GRAY)
            ax.xaxis.label.set_color(GRAY)
        sns.despine(fig=fig, left=True)
        fig.text(0.034, 0.138, "■  Original", color=BLUE, weight="bold")
        fig.text(0.134, 0.138, "■  Selective", color=GREEN, weight="bold")
        fig.text(
            0.25,
            0.138,
            "Zero is cash. Costs are 10 bp per side. "
            "AAPL, MSFT and SPY exceeded the $100 limit. Ridge stayed flat.",
            color=GRAY,
        )
        fig.text(
            0.034,
            0.082,
            "The ceiling adds every upward move between minute opens "
            "on the strongest day for each stock. "
            "It assumes perfect foresight and free trading.",
            color=GRAY,
        )
        fig.text(
            0.034,
            0.032,
            "FirstRate Data samples   /   Six earlier sessions for calibration   /   "
            "Same four evaluation dates   /   Dec 24 closed early   /   "
            "Historical simulation only",
            color=GRAY,
            fontsize=10.5,
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=132, facecolor="white")
        with output.open("xb") as stream:
            stream.write(buf.getbuffer())
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(BASE / "returns.json", parser.parse_args().output)


if __name__ == "__main__":
    main()
