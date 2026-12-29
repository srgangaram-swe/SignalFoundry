"""Render the reproducible synthetic comparison. No market data in this chart."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Annotated, Literal, Self

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pydantic import Field, FiniteFloat, model_validator

from signal_foundry.boundary import encode, read_file
from signal_foundry.trading.models import Record
from signal_foundry.trading.policy_lab.contracts import (
    EXECUTE,
    NEWS,
    SELECT,
    Mode,
    PolicyReport,
)

BASE = Path(__file__).resolve().parents[1] / "docs/evidence/workstation"
DEMO = "070ea5d4440176bd9ba42525b5b45c145940bd48e9dcc2a75fdd038b3f16a28e"
INK = "#142E43"
MUTED = "#425B70"
NAVY = "#285CA6"
GREEN = "#007462"
ORANGE = "#AF471A"
LABELS = {
    "cash": "Cash",
    "passive": "All-day hold",
    "momentum": "Momentum",
    "boost": "Plain XGBoost",
    "robust": "Robust XGBoost",
    "forest": "Random forest",
    "bag": "Bagged XGBoost",
    "counts": "Bags + counts",
    "tone": "Bags + tone",
    "bag_q": "Bags + Q",
    "bag_ppo": "Bags + PPO",
    "immediate": "Immediate",
    "midpoint": "Wait 2 min",
    "q_timing": "Q-learning",
    "ppo_timing": "PPO",
}
Five = Annotated[tuple[FiniteFloat, ...], Field(min_length=5, max_length=5)]


class Result(Record):
    method: Mode
    gross: FiniteFloat
    fees: FiniteFloat = Field(ge=0)
    net: Five


class Example(Record):
    kind: Literal["five-day-fixture-v1"] = "five-day-fixture-v1"
    rows: tuple[Result, ...]
    hindsight: Five

    @model_validator(mode="after")
    def verify(self) -> Self:
        if tuple(r.method for r in self.rows) != SELECT + NEWS + EXECUTE or any(
            abs(sum(r.net) - r.gross + r.fees) > 1e-8 for r in self.rows
        ):
            raise ValueError("Expected the complete fixed comparison")
        if any(sum(r.net) >= 0 for r in self.rows[-4:]) or not all(
            0 <= v < 10 for v in self.hindsight
        ):
            raise ValueError("Recheck chart annotations against the example")
        return self


def export(report: Path, output: Path) -> None:
    """Keep only the synthetic outcomes needed for the chart."""
    r = PolicyReport.model_validate_json(read_file(report))
    if r.source != "fixture" or r.plan_digest != DEMO or r.backend != "xgboost":
        raise ValueError("This plot accepts only the fixed five-day XGBoost fixture")
    data = Example(
        rows=tuple(
            Result(
                method=t.method,
                gross=t.totals.gross,
                fees=t.totals.costs,
                net=t.totals.daily,
            )
            for t in r.trials
            if t.totals is not None
        ),
        hindsight=tuple(v for v in r.hindsight if v is not None),
    )
    with output.open("xb") as out:
        out.write(encode(data.wire()) + b"\n")


def render(source: Path, output: Path) -> None:
    """Show the gap between a change in cost and the total net result."""
    data = Example.model_validate_json(read_file(source))
    with (
        sns.axes_style("whitegrid", rc={"grid.color": "#DCE5EC"}),
        sns.plotting_context("notebook"),
    ):
        fig, (a, b) = plt.subplots(
            1, 2, figsize=(14.8, 7.4), gridspec_kw={"width_ratios": [1.15, 1]}
        )
        try:
            fig.subplots_adjust(
                top=0.72, bottom=0.235, left=0.16, right=0.955, wspace=0.46
            )
            fig.text(
                0.037,
                0.904,
                "A cheaper entry can still leave a loss",
                fontsize=23,
                color=INK,
                weight="bold",
            )
            fig.text(
                0.038,
                0.842,
                "SYNTHETIC ONLY    /    5 test days    /    5 stocks    /    1 share"
                "    /    10 bp per side    /    15 refits    /    seed 17",
                color=MUTED,
                fontsize=11,
            )
            strategies = data.rows[:-4]
            a.set_title(
                "Stock selection",
                fontsize=16,
                color=INK,
                loc="left",
                pad=36,
                weight="bold",
            )
            a.text(
                0,
                1.045,
                "Five-day result in dollars",
                transform=a.transAxes,
                fontsize=11,
                color=MUTED,
            )
            names = [LABELS[r.method] for r in strategies]
            for vals, color, marker, label in (
                ([r.gross for r in strategies], NAVY, "o", "Before fees"),
                ([sum(r.net) for r in strategies], GREEN, "D", "After fees"),
            ):
                sns.scatterplot(
                    x=vals,
                    y=names,
                    color=color,
                    s=82,
                    marker=marker,
                    ax=a,
                    label=label,
                    edgecolor="white",
                    linewidth=0.8,
                )
            a.set_xlim(-0.32, 5.05)
            a.set_ylim(len(names) - 0.35, -0.75)
            a.axvline(0, lw=1, c=MUTED, zorder=0)
            a.grid(axis="y", alpha=0.5)
            a.legend(
                loc="upper left",
                ncol=2,
                frameon=False,
                bbox_to_anchor=(-0.03, -0.1),
                borderaxespad=0,
                fontsize=10,
            )
            timing = data.rows[-4:]
            b.set_title(
                "Same 45 purchases",
                fontsize=16,
                color=INK,
                loc="left",
                pad=36,
                weight="bold",
            )
            b.text(
                0,
                1.045,
                "Daily savings versus immediate entry, cents",
                fontsize=11,
                color=MUTED,
                transform=b.transAxes,
            )
            for i, r in enumerate(timing[1:]):
                savings = 100 * (np.asarray(r.net) - np.asarray(timing[0].net))
                sns.scatterplot(
                    x=savings,
                    y=np.full(5, i),
                    ax=b,
                    color=NAVY,
                    s=75,
                    alpha=0.87,
                    edgecolor="white",
                    linewidth=0.7,
                )
                sns.scatterplot(
                    x=[savings.mean()],
                    y=[i + 0.22],
                    ax=b,
                    marker="D",
                    s=76,
                    color=ORANGE,
                )
            b.set_yticks(range(3), [LABELS[r.method] for r in timing[1:]])
            b.axvline(0, lw=1, c=MUTED, zorder=0)
            b.set_ylim(2.75, -0.48)
            b.grid(axis="y", visible=False)
            b.set_xlim(-6, 12)
            b.text(
                0,
                -0.164,
                "Blue circles show days.",
                transform=b.transAxes,
                color=NAVY,
                fontsize=10,
            )
            b.text(
                0.49,
                -0.164,
                "Orange diamonds show means.",
                transform=b.transAxes,
                color=ORANGE,
                fontsize=10,
            )
            for ax in (a, b):
                ax.tick_params(labelsize=11, colors=INK)
                sns.despine(ax=ax, left=True, bottom=True)
            worst = min(sum(x.net) for x in timing)
            best = max(sum(x.net) for x in timing)
            fig.text(
                0.038,
                0.076,
                f"All four entry schedules lost {abs(best):.2f} to "
                f"{abs(worst):.2f} USD after fees. "
                "With hindsight the best one-share day on this grid made "
                f"{max(data.hindsight):.2f} USD.",
                color=INK,
                fontsize=11,
            )
            fig.text(
                0.038,
                0.032,
                "Synthetic prices and news. Both cash markers coincide at zero. "
                "It cannot establish trading performance.",
                color=MUTED,
                fontsize=10,
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=145, facecolor="white")
            with output.open("xb") as out:
                out.write(buf.getvalue())
        finally:
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixture-report", type=Path)
    args = parser.parse_args()
    if args.fixture_report:
        export(args.fixture_report, args.output)
    else:
        render(BASE / "policy.json", args.output)
