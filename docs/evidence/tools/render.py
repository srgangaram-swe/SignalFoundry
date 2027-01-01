"""Draw a synthetic channel and a historical comparison from the published summary."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

INK, MUTED = "#132E45", "#405E77"
PRICE, TOP, LOW = "#526D83", "#AC4512", "#006DA5"
KNOWN, DAYS, SEED = 120, 150, 12
EXPECTED = "b413565bbc086fda5151da620549683526114c653548f232cc8c9fa9a4966208"


def export(fig):
    output = BytesIO()
    fig.savefig(output, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    return output.getvalue()


def channel():
    """Fit days 1 through 120 once, then test the next 30 closes."""
    from signal_foundry.trading.support import lines, swings

    rng = np.random.default_rng(SEED)
    t = np.arange(DAYS)
    wave = 0.07 * np.sin(2 * np.pi * t / 21)
    fall = -0.012 * np.maximum(t - 128, 0)
    close = 100 * np.exp(0.0022 * t + wave + fall + rng.normal(0, 0.011, DAYS))
    reach = np.abs(rng.normal(0, 0.012, (2, DAYS)))
    high, low = close * np.exp(reach[0]), close * np.exp(-reach[1])
    model = lines(high[:KNOWN], low[:KNOWN])
    if model is None:
        raise ValueError("The demonstration needs a fitted channel")
    peaks, troughs = swings(high[:KNOWN], low[:KNOWN])
    bands = np.array([model.at(i) for i in range(DAYS)])
    under = close < bands[:, 0]
    broken = next(
        i
        for i in range(KNOWN, DAYS)
        if close[i] < 0.97 * bands[i, 0] or (under[i] and under[i - 1])
    )
    day = t + 1
    fig, ax = plt.subplots(figsize=(11, 6.6))
    fig.subplots_adjust(left=0.09, right=0.84, bottom=0.20, top=0.76)
    fig.text(
        0.04,
        0.925,
        "INVENTED PRICES    /    LINEAR SUPPORT VECTOR MACHINE",
        size=11,
        weight="bold",
        color=MUTED,
    )
    fig.text(
        0.04,
        0.853,
        f"The first confirmed break came on day {broken+1}",
        size=21,
        weight="bold",
    )
    fig.text(
        0.04,
        0.8,
        "Triangles mark the swing highs and lows used in the fit. Dashes extend the same lines.",
        size=12,
        color=MUTED,
    )
    sns.lineplot(x=day, y=close, color=PRICE, lw=1.85, ax=ax)
    for side, color, label in ((1, TOP, "Resistance"), (0, LOW, "Support")):
        values = bands[:, side]
        sns.lineplot(x=day[:KNOWN], y=values[:KNOWN], color=color, lw=2, ax=ax)
        sns.lineplot(
            x=day[KNOWN - 1 :], y=values[KNOWN - 1 :], color=color, lw=2, ls="--", ax=ax
        )
        ax.text(DAYS + 2, values[-1], label, size=12, va="center", color=color)
    ax.text(DAYS + 2, close[-1], "Close", size=12, va="center", color=PRICE)
    for where, data, color, marker in (
        (peaks, high, TOP, "v"),
        (troughs, low, LOW, "^"),
        ([broken], close, INK, "o"),
    ):
        sns.scatterplot(
            x=day[where],
            y=data[where],
            color=color,
            marker=marker,
            s=88,
            edgecolor="white",
            linewidth=1.3,
            ax=ax,
            zorder=4,
        )
    ax.axvline(KNOWN + 0.5, color=MUTED, lw=1, ls=":")
    ax.text(
        KNOWN + 2,
        0.015,
        "After the fit",
        transform=ax.get_xaxis_transform(),
        color=MUTED,
        size=11,
    )
    ax.set(
        xlim=(0, DAYS + 1),
        xticks=[1, 30, 60, 90, 120, 150],
        xlabel="Day",
        ylabel="Price in arbitrary units",
    )
    ax.grid(axis="y", color="#E0E7ED")
    sns.despine(ax=ax)
    fig.text(
        0.04,
        0.078,
        "A break needs two closes below support or one more than 3% below it.",
        size=12,
        weight="bold",
    )
    fig.text(
        0.04,
        0.033,
        f"Seed {SEED}   /   Fit once on days 1–{KNOWN}   /   "
        f"Inspect days {KNOWN+1}–{DAYS}   /   No trade simulation",
        size=11,
        color=MUTED,
    )
    return export(fig)


def sensitivity():
    raw = Path(__file__).with_name("results.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Review the aggregate input before drawing it")
    study = json.loads(raw)
    selected = {
        "Trend, in Ether while it leads Bitcoin": "Ether rotation",
        "Trend, cash on turbulent days": "Turbulence filter",
        "Buy near SVM support": "Support bounce",
    }
    if set(selected) != set(study["chosen"]):
        raise ValueError("Show all three preselected rules")
    labels = {
        "Hold Bitcoin": "Hold Bitcoin",
        "Daily Bitcoin trend": "Bitcoin trend",
        **selected,
    }
    columns = {
        "annual_growth_pct": "Base costs",
        "annual_growth_at_double_cost_pct": "Double costs",
        "annual_growth_a_day_late_pct": "One day later",
    }
    matrix = np.array(
        [[study["rules"][key]["later"][metric] for metric in columns] for key in labels]
    )
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    fig.subplots_adjust(left=0.252, right=0.961, bottom=0.248, top=0.72)
    fig.text(
        0.04,
        0.93,
        "HISTORICAL SIMULATION    /    ANNUALIZED NET GROWTH",
        size=11,
        color=MUTED,
        weight="bold",
    )
    fig.text(
        0.04,
        0.851,
        "Ether rotation lost its lead when costs doubled",
        size=20,
        weight="bold",
    )
    fig.text(
        0.04,
        0.788,
        "The first two rows are benchmarks. The last three came from the 2020–22 selection.",
        size=12,
        color=MUTED,
    )
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=sns.blend_palette(["#F3A66D", "#F7F9FB", "#67BDB6"], as_cmap=True),
        vmin=-40,
        vmax=40,
        center=0,
        cbar=False,
        annot=matrix / 100,
        fmt=".1%",
        linewidths=3,
        linecolor="white",
        xticklabels=list(columns.values()),
        yticklabels=list(labels.values()),
        annot_kws={"size": 14, "weight": "bold", "color": INK},
    )
    ax.tick_params(axis="both", labelrotation=0, length=0, pad=7, labelsize=12)
    ax.xaxis.tick_top()
    fig.text(
        0.04,
        0.174,
        "January 1, 2023 to December 28, 2026    /    1,458 days already used in earlier research",
        size=11.5,
        weight="bold",
    )
    fig.text(
        0.04,
        0.117,
        "Each stress changes one assumption. Bitcoin and Ether cost 0.40% per side at base rates.",
        size=11.5,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.055,
        "Source: Binance Vision   /   Simulated returns   /   CC BY-NC-SA 4.0",
        size=10.5,
        color=MUTED,
    )
    return export(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory for both figures")
    args = parser.parse_args()
    sns.set_theme(
        context="notebook",
        style="white",
        font="DejaVu Sans",
        rc={
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        },
    )
    images = {"lines.png": channel(), "sensitivity.png": sensitivity()}
    args.destination.mkdir(exist_ok=False)
    for name, content in images.items():
        with (args.destination / name).open("xb") as file:
            file.write(content)


if __name__ == "__main__":
    # Use the adjacent implementation even in an isolated plotting environment.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
