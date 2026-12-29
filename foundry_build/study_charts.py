"""Draw the public five-day examples from their validated synthetic totals."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from foundry_build.policy_history import publish_files
from foundry_build.policy_plot import GREEN, INK, MUTED, NAVY, ORANGE
from foundry_build.study_examples import Examples, Flow
from signal_foundry.boundary import read_file

MORNING = (
    "Hold from 09:36",
    "Breakout",
    "Breakout + volume",
    "Shared model",
    "Smoothed states",
    "Hold from 10:31",
    "RSI",
    "MACD",
    "VWAP",
    "Relative volume",
    "Two votes + volume",
    "Price model",
    "Price + indicators",
    "Price with veto",
    "Combined",
)
TIMING = {
    "settled.slow": "Every 40 min",
    "settled.fast": "Every minute",
    "immediate.fast": "Immediate reuse",
    "settled.bounce": "After an uptick",
    "settled.rank_time": "Forced price",
    "settled.rank_phase": "Forced phase",
}
INPUTS = (
    "Price features",
    "FFT power",
    "Power + phase",
    "STFT 16 min",
    "STFT 32 min",
    "STFT 64 min",
    "All three",
)


def costs(ax: Axes, rows: tuple[Flow, ...], labels: tuple[str, ...]) -> None:
    """Three fixed cost assumptions with distinct shapes and an explicit zero."""
    y = np.arange(len(rows))
    ticks = [f"{label}   ({r.trips})" for label, r in zip(labels, rows, strict=True)]
    stops = (
        ("gross", "Gross", NAVY, "s"),
        ("net", "After fees", GREEN, "o"),
        ("doubled", "Double fees", ORANGE, "^"),
    )
    for i, (key, label, color, marker) in enumerate(stops):
        sns.scatterplot(
            ax=ax,
            x=[getattr(r, key) for r in rows],
            y=y + (i - 1) * 0.17,
            color=color,
            marker=marker,
            s=75,
            edgecolor="white",
            linewidth=0.7,
            label=label,
            zorder=3,
        )
    ax.axvline(0, color=INK, lw=1.1, zorder=1)
    ax.set_yticks(y, labels=ticks)
    ax.set_ylim(len(y) - 0.48, -0.52)
    ax.margins(x=0.1)
    ax.set_xlabel("Five-day profit or loss in USD", labelpad=9, color=MUTED)
    ax.tick_params(labelcolor=INK, length=0, labelsize=11, pad=7)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True, bottom=True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        fontsize=10,
        handletextpad=0.2,
        columnspacing=1,
        frameon=False,
    )


def _errors(ax: Axes, study: Examples) -> None:
    """Show absolute forecast errors against no change on identical labels."""
    rows = study.forecasts
    y = np.arange(len(INPUTS))
    for i, (hold, color, marker) in enumerate(((5, NAVY, "o"), (15, ORANGE, "s"))):
        delta = [v.zero - v.test for v in rows if v.hold == hold]
        sns.scatterplot(
            ax=ax,
            x=delta,
            y=y + i * 0.08,
            color=color,
            s=80,
            edgecolor="white",
            marker=marker,
            label=f"{hold} min",
        )
        for j, d in enumerate(delta):
            ax.text(
                d + 0.12, j + i * 0.08, f"{d:+.3f}", va="center", fontsize=10, color=INK
            )
    ax.set_yticks(y, labels=INPUTS)
    ax.set_ylim(len(y) - 0.45, -0.5)
    ax.axvline(0, color=INK, lw=1.1)
    values = [v.zero - v.test for v in rows]
    ax.set_xlim(min(0, min(values)) - 0.1, max(0, max(values)) + 0.86)
    ax.set_xlabel(
        "Reduction in absolute error vs. no change (bp)", labelpad=9, color=MUTED
    )
    ax.tick_params(labelcolor=INK, length=0, labelsize=11, pad=7)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True, bottom=True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)


def _page(fig: Figure, header: str, caption: str, study: Examples) -> None:
    fig.text(0.045, 0.94, header, color=INK, weight="bold", size=21)
    fig.text(
        0.045,
        0.897,
        "SYNTHETIC   /   seed 17    •    5 stocks    •    20 prior sessions "
        f"per fit    •    5 test days    •    CPU, XGBoost {study.worker.xgboost}",
        color=MUTED,
        fontsize=12,
    )
    fig.text(0.045, 0.085, caption, fontsize=11.5, color=INK)
    fig.text(
        0.045,
        0.041,
        "Round trips in parentheses. One share at a time. Charges of "
        "10 or 20 bp per side with the same trades. All idle days count.",
        color=MUTED,
        fontsize=11,
    )


def _morning(fig: Figure, s: Examples) -> None:
    _page(
        fig,
        "One decision per day",
        "The panels use different decision times. Compare methods "
        "within a panel. Each dot totals the same five artificial sessions.",
        s,
    )
    for i, (start, end, title) in enumerate(
        ((0, 5, "After the opening range"), (5, len(MORNING), "After the first hour"))
    ):
        x = 0.16 + i * 0.50
        ax = fig.add_axes((x, 0.217, 0.30, 0.535))
        costs(ax, s.morning[start:end], MORNING[start:end])
        fig.text(x, 0.819, title, fontsize=15, color=INK, weight="bold")


def _timing(fig: Figure, s: Examples) -> None:
    lookup = {r.method: r for r in s.timing}
    withheld = sum(r.trips for r in s.timing[:15] if r.method not in TIMING)
    if withheld or any(r.targets for r in s.timing):
        raise ValueError("The caption requires idle threshold rules and no target hits")
    _page(
        fig,
        "What did a faster decision cost?",
        "Settled cash unless marked otherwise. Nine model rules stayed "
        "in cash. No strategy earned $10 in a day on these artificial prices.",
        s,
    )
    ax = fig.add_axes((0.162, 0.217, 0.296, 0.535))
    costs(ax, tuple(lookup[k] for k in TIMING), tuple(TIMING.values()))
    _errors(fig.add_axes((0.605, 0.217, 0.347, 0.535)), s)
    fig.text(
        0.162,
        0.819,
        "Five active rules and a cash variant",
        fontsize=14,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.605,
        0.819,
        "Forecasts on 7,500 returns per horizon",
        fontsize=14,
        color=INK,
        weight="bold",
    )


def draw(source: Path, destination: Path) -> None:
    """Require the compact, validated example. Keep existing plots untouched."""
    example = Examples.model_validate_json(read_file(source))
    target = destination.absolute()
    paths = (target / "morning.png", target / "frequency.png")
    outputs = {}
    if any(p.exists() for p in paths):
        raise FileExistsError("Choose an unused destination")
    with (
        sns.axes_style("whitegrid", rc={"grid.color": "#DCE5EC"}),
        sns.plotting_context("notebook"),
    ):
        for file, chart in zip(paths, (_morning, _timing), strict=True):
            fig = plt.figure(figsize=(14.25, 7.6))
            buf = io.BytesIO()
            try:
                chart(fig, example)
                fig.savefig(buf, format="png", dpi=140, facecolor="white")
            finally:
                plt.close(fig)
            outputs[file] = buf.getvalue()
    publish_files(outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    draw(args.source, args.destination)
