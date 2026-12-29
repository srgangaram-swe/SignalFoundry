"""Plot only the sessions in one validated design. Keep historical outputs private."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from foundry_build.policy_plot import GREEN, INK, LABELS, MUTED, NAVY, ORANGE
from foundry_build.policy_reference import Reports, summarize
from signal_foundry.boundary import read_file
from signal_foundry.trading.policy_lab.contracts import EXECUTE, PolicyReport
from signal_foundry.trading.policy_lab.plan import TARGET


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _target(ax: Any, reports: Reports) -> None:
    bounds = [v if v is not None else np.nan for r in reports for v in r.hindsight]
    daily: list[float] = []
    for r in reports:
        book = next(t for t in r.trials if t.method == "bag")
        if book.totals:
            daily.extend(book.totals.daily)
    xs = np.arange(1, len(bounds) + 1)
    present = np.isfinite(bounds)
    sns.scatterplot(
        x=xs, y=daily, color=NAVY, s=52, marker="o", label="Bagged boosting", ax=ax
    )
    if present.any():
        sns.scatterplot(
            x=xs,
            y=bounds,
            color=GREEN,
            s=44,
            marker="D",
            label="Hindsight ceiling",
            ax=ax,
        )
    ax.axhline(0, color=MUTED, linewidth=1, zorder=1.7)
    ax.axhline(TARGET, color=ORANGE, linestyle="--", linewidth=1.6)
    step = max(1, (len(xs) + 7) // 8)
    ax.set_xticks(sorted({1, *range(step, len(xs) + 1, step)}))
    ax.set_xlim(0.2, len(bounds) + 0.8)
    ax.set_ylim(
        min(-1.5, min(daily) - 0.75),
        max(TARGET, max(daily), max((v for v in bounds if np.isfinite(v)), default=0.0))
        + 0.9,
    )
    ax.set_ylabel("Daily net (USD)", color=MUTED)
    ax.set_xlabel("Test session in chronological order", color=MUTED)
    ax.set_title(
        "Could one share earn $10?",
        loc="left",
        fontsize=15,
        color=INK,
        pad=36,
        weight="bold",
    )
    ax.text(
        0,
        1.044,
        "Dashed line · daily goal     |     "
        f"{_count(int((~present).sum()), 'missing ceiling')}",
        color=MUTED,
        transform=ax.transAxes,
        fontsize=10,
    )
    ax.legend(
        frameon=False,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.18),
        fontsize=10,
    )
    ax.grid(axis="x", visible=False)


def _savings(ax: Any, data: dict[str, Any]) -> None:
    amounts = {s["method"]: np.asarray(s["block_daily"]) for s in data["strategies"]}
    anchor = amounts["immediate"]
    methods = EXECUTE[1:]
    for i, name in enumerate(methods):
        savings = (amounts[name] - anchor) * 100
        # Spread points deterministically in time order. Horizontal distance
        # alone measures savings. Mark the mean outside the cloud.
        offsets = np.linspace(-0.13, 0.13, len(savings)) if len(savings) > 1 else [0.0]
        sns.scatterplot(x=savings, y=np.add(offsets, i), color=NAVY, s=46, ax=ax)
        sns.scatterplot(
            x=[savings.mean()], y=[i + 0.33], color=ORANGE, marker="D", s=75, ax=ax
        )
    ax.axvline(0, linewidth=1, color=MUTED, zorder=1.7)
    ax.set_yticks(range(len(methods)), [LABELS[k] for k in methods])
    ax.set_ylim(len(methods) - 0.35, -0.5)
    ax.set_title(
        "Did waiting help?", loc="left", fontsize=15, color=INK, pad=36, weight="bold"
    )
    ax.text(
        0,
        1.044,
        "Same orders and exits   |   Positive values favor waiting",
        transform=ax.transAxes,
        fontsize=10,
        color=MUTED,
    )
    ax.set_xlabel("Savings vs immediate entry (cents per day)", color=MUTED)
    ax.text(
        0.5,
        -0.22,
        f"Circles · {_count(len(anchor), 'test block')}     Diamond · mean",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=10,
        ha="center",
    )
    ax.grid(axis="y", visible=False)


def render(reports: Reports, output: Path) -> None:
    """Reject incomplete or repeated evaluations before opening the output."""
    data = summarize(reports)
    first, last = reports[0], reports[-1]
    label = "HISTORICAL SIMULATION" if first.source == "historical" else "SYNTHETIC"
    with (
        sns.axes_style("whitegrid", rc={"grid.color": "#DFE7EC"}),
        sns.plotting_context("notebook"),
    ):
        fig, (a, b) = plt.subplots(1, 2, figsize=(14.8, 6.8))
        try:
            fig.subplots_adjust(
                top=0.72, bottom=0.285, left=0.077, right=0.96, wspace=0.35
            )
            fig.text(
                0.033,
                0.906,
                "Daily limits and the price of waiting",
                color=INK,
                fontsize=22,
                weight="bold",
            )
            fig.text(
                0.034,
                0.85,
                f"{label}    /    {first.days[0]} to {last.days[-1]}    /    "
                f"{_count(data['days'], 'day')}    /    "
                f"{data['symbols']} stocks    /    "
                f"{first.backend}    /    seed {first.seed}",
                color=MUTED,
                fontsize=11,
            )
            _target(a, reports)
            _savings(b, data)
            sns.despine(fig=fig, left=True, bottom=True)
            fig.text(
                0.034,
                0.091,
                "The ceiling uses future prices and skips losses. It applies only "
                "to the nine scheduled trades. Missing prices leave it unknown.",
                color=INK,
                fontsize=10.5,
            )
            fig.text(
                0.034,
                0.041,
                f"Each block covers {_count(len(first.days), 'test day')}. "
                "Timing savings use a separate fixed set of purchases. "
                "Simulated opens, one share, 10 bp per side.",
                color=MUTED,
                fontsize=10.5,
            )
            body = io.BytesIO()
            fig.savefig(body, format="png", dpi=145, facecolor="white")
            with output.open("xb") as out:
                out.write(body.getvalue())
        finally:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    if len(args.reports) > 64:
        parser.error("Supply up to 64 blocks.")
    render(
        [
            PolicyReport.model_validate_json(read_file(f, 512 << 10))
            for f in args.reports
        ],
        args.output,
    )
