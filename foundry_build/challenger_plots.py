"""Render only the checked daily and rolling summaries. No access to raw prices."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from foundry_build.daily_plot import ORANGE
from foundry_build.return_plot import BASE, BLUE, GRAY, GREEN, INK

LABEL = {
    "gradient_boosting": "Histogram boosting",
    "random_forest": "Random forest",
    "extra_trees": "Extra Trees",
    "historical_mean": "Historical mean",
    "momentum_baseline": "Momentum",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "ridge": "Ridge",
    "neural": "Neural net",
    "histogram": "Histogram boosting",
    "forest": "Random forest",
    "ensemble": "Ensemble",
    "q_learning": "Q-learning",
    "momentum": "Momentum",
    "recheck": "Recheck",
    "band": "Hold while positive",
}
EVIDENCE = "SIGNAL FOUNDRY     /     HISTORICAL SIMULATION     /     SEED 42"


def _save(fig: Figure, output: Path) -> None:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, facecolor="white")
    with output.open("xb") as f:
        f.write(buffer.getvalue())


def _header(fig: Figure, title: str, subtitle: str) -> None:
    fig.text(0.034, 0.953, EVIDENCE, color=GREEN, weight="bold", fontsize=11)
    fig.text(0.034, 0.893, title, fontsize=22, weight="bold", color=INK)
    fig.text(0.034, 0.845, subtitle, fontsize=12.5, color=GRAY)


def _rows(ax: Axes, names: list[str], title: str, xlabel: str) -> None:
    ax.set_ylim(len(names) - 0.45, -0.55)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="y", colors=INK, labelsize=11.5)
    ax.tick_params(axis="x", colors=GRAY, labelsize=11)
    ax.set_title(title, color=INK, pad=16, loc="left", fontsize=14, weight="bold")
    ax.set_xlabel(xlabel, fontsize=11.5, labelpad=9, color=GRAY)
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#dce5ee", linewidth=0.9)
    ax.axvline(0, color=GRAY, lw=1.2, zorder=1)
    sns.despine(ax=ax, left=True, bottom=True)


def daily(source: Path, output: Path) -> None:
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
    rows = []
    for i, group in enumerate(data["groups"]):
        if len(group["scores"]) != 8 or group["sessions"] != 1057:
            raise ValueError("Incomplete daily group")
        for score in group["scores"]:
            low, mid, high = score["vs_ridge_bps"]
            rows.append(
                dict(
                    model=score["model"],
                    row=order.index(score["model"]) + (0.15 if i else -0.15),
                    net=100 * score["return_net"],
                    gap=mid,
                    lo=low,
                    hi=high,
                    style=i,
                )
            )
    frame = pd.DataFrame(rows)
    hold = data["groups"][0]["hold"]["return_net"] * 100
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 8.45))
    try:
        fig.subplots_adjust(top=0.74, bottom=0.20, left=0.163, right=0.96, wspace=0.138)
        _header(
            fig,
            "XGBoost led long/short returns, but its lead was uncertain",
            "1,057 sessions from January 2014 to March 2018. Both strategies "
            "used the same nine stocks, five-session rebalancing and costs.",
        )
        for i, (color, marker, text) in enumerate(
            ((GREEN, "o", "Long only"), (BLUE, "s", "Long and short"))
        ):
            part = frame[frame["style"] == i]
            for ax, key in ((left, "net"), (right, "gap")):
                sns.scatterplot(
                    data=part,
                    x=key,
                    y="row",
                    ax=ax,
                    s=73,
                    marker=marker,
                    color=color,
                    edgecolor="white",
                    linewidth=0.9,
                    legend=False,
                    zorder=4,
                )
            for _, v in part.iterrows():
                if v["model"] != "ridge":
                    sns.lineplot(
                        x=[v["lo"], v["hi"]],
                        y=[v["row"]] * 2,
                        ax=right,
                        color=color,
                        linewidth=2,
                        errorbar=None,
                        sort=False,
                        estimator=None,
                    )
                left.text(
                    v["net"] + (-1.7 if -9 < v["net"] < 0 else 1.7),
                    v["row"],
                    f"{v['net']:.1f}%",
                    color=color,
                    ha="right" if -9 < v["net"] < 0 else "left",
                    fontsize=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.2),
                    va="center",
                    weight="bold",
                )
            fig.text(
                0.034 + 0.137 * i,
                0.798,
                ("●   " if i == 0 else "■   ") + text,
                weight="bold",
                color=color,
            )
        fig.text(
            0.34,
            0.798,
            f"Dashed line    Equal-weight hold  {hold:.2f}%",
            color=ORANGE,
            weight="bold",
        )
        left.axvline(hold, ls="--", lw=2, color=ORANGE)
        _rows(
            left,
            [LABEL[x] for x in order],
            "After costs",
            "Net return over the full period (%)",
        )
        _rows(
            right,
            [""] * 8,
            "Daily advantage over Ridge",
            "Paired mean return difference (basis points per day)",
        )
        left.set_xlim(-23, 57)
        right.set_xlim(-6.5, 4.5)
        fig.text(
            0.034,
            0.076,
            "Intervals use 10,000 circular resamples of 20-session blocks. "
            "We adjust for 30 comparisons at a 95% family level. Zero means a tie.",
            color=GRAY,
            fontsize=11,
        )
        fig.text(
            0.034,
            0.035,
            "The right panel uses Ridge as the reference. The WIKI sample "
            "has survivorship bias. The passive basket had different risk exposure.",
            color=GRAY,
            fontsize=10.5,
        )
        _save(fig, output)
    finally:
        plt.close(fig)


def _error_panel(ax: Axes, cohort: dict[str, Any], period: int) -> None:
    values = cohort[f"errors_{period}m"]
    models = (
        ("catboost", "histogram", "neural", "xgboost")
        if period == 5
        else ("ridge", "forest", "histogram", "ensemble")
    )
    for shift, color, marker, suffix in (
        (-0.15, GREEN, "o", "own"),
        (0.15, BLUE, "s", "peers"),
    ):
        x = [values[m + "_" + suffix]["mae"] for m in models]
        y = [j + shift for j in range(4)]
        sns.scatterplot(x=x, y=y, s=72, marker=marker, ax=ax, color=color, legend=False)
        for a, b in zip(x, y, strict=True):
            ax.text(
                a + (0.3 if period == 5 else 0.5),
                b,
                f"{a:.2f}",
                va="center",
                color=color,
                fontsize=10.5,
            )
    baseline = values["zero"]["mae"]
    ax.axvline(baseline, ls="--", color=ORANGE, lw=2)
    n = cohort[f"decisions_{period}m"]
    _rows(
        ax,
        [LABEL[m] for m in models],
        f"{period} minutes   /   {n:,} windows",
        "Mean absolute forecast error (bp)    ·    lower is better",
    )
    ax.set_xlim(0, 18 if period == 5 else 30)
    ax.set_xticks(range(0, 19, 3) if period == 5 else range(0, 31, 5))


def rolling(source: Path, output: Path) -> None:
    data = json.loads(source.read_bytes())
    group = data["cohorts"]["new_names"]
    if (
        data["schema"] != "paired-forecasts-1"
        or not data["historical_only"]
        or len(group["symbols"]) != 10
        or len(group["decisions"]) != 15
    ):
        raise ValueError("Wrong paired forecast study")
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig = plt.figure(figsize=(14, 9.7))
    try:
        _header(
            fig,
            "A flat-price forecast was hard to beat on ten new stocks",
            "We refit every two hours from December 21 to 24, 2026. "
            "All ten names share four dates. The 30-minute forecasts overlap.",
        )
        fig.text(0.034, 0.798, "●   Stock only", color=GREEN, weight="bold")
        fig.text(0.187, 0.798, "■   With peers", color=BLUE, weight="bold")
        fig.text(
            0.335,
            0.798,
            "Dashed line    No change     /     "
            f"{group['errors_5m']['zero']['mae']:.2f} bp at five minutes     /     "
            f"{group['errors_30m']['zero']['mae']:.2f} bp at 30 minutes",
            color=ORANGE,
            weight="bold",
        )
        axes = [fig.add_axes((left, 0.495, 0.325, 0.231)) for left in (0.153, 0.639)]
        for period, ax in zip((5, 30), axes, strict=True):
            _error_panel(ax, group, period)
        fees = fig.add_axes((0.102, 0.156, 0.41, 0.18))
        curves = [x for x in group["decisions"] if x["model"] == "q_learning"]
        for item in curves:
            own = item["features"] == "own"
            color = GREEN if own else BLUE
            x = [0, 10, 20, 30]
            y = [item["gross"] - item["costs"] * v / 10 for v in x]
            sns.lineplot(
                x=x,
                y=y,
                color=color,
                ax=fees,
                marker="o" if own else "s",
                linewidth=2.5,
                errorbar=None,
                estimator=None,
            )
        fees.set_xticks([0, 10, 20, 30])
        fees.axhline(0, color=GRAY, lw=1)
        fees.set_xlabel("Cost per side (bp)   ·   same simulated trades", color=GRAY)
        fees.set_ylabel("Net P&L (USD)", color=GRAY)
        fees.set_title(
            "Q-learning gave up its gain at double cost",
            loc="left",
            color=INK,
            weight="bold",
            pad=16,
            fontsize=13,
        )
        sns.despine(ax=fees)
        fig.text(
            0.568,
            0.342,
            "Where did the extra gross profit go?",
            color=INK,
            fontsize=14,
            weight="bold",
        )
        single, paired = curves
        difference = paired["gross"] - single["gross"]
        fig.text(
            0.568,
            0.288,
            f"At 10 bp per side, stock-only Q-learning made {single['trades']} trades",
            fontsize=11.5,
            color=INK,
        )
        fig.text(
            0.568,
            0.253,
            "and kept ${:.2f}. Peer inputs raised gross profit by ${:.2f}".format(
                single["net"], difference
            ),
            parse_math=False,
            fontsize=11.5,
            color=INK,
        )
        fig.text(
            0.568,
            0.218,
            "but required {} trades and left ${:.2f} after costs.".format(
                paired["trades"], paired["net"]
            ),
            parse_math=False,
            fontsize=11.5,
            color=INK,
        )
        fig.text(
            0.568,
            0.16,
            "Both policies lost money on the nine earlier stocks.",
            fontsize=11.5,
            color=INK,
            weight="bold",
        )
        fig.text(
            0.034,
            0.041,
            "FirstRate Data samples. Separate $500 simulations with one share "
            "per name. The dates had already been studied.",
            color=GRAY,
            fontsize=10.5,
        )
        _save(fig, output)
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    out.mkdir(exist_ok=False)
    daily(BASE / "boosted.json", out / "boosted.png")
    rolling(BASE / "rolling.json", out / "rolling.png")


if __name__ == "__main__":
    main()
