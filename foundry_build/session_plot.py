"""Show the accounting behind two daily goals, using only a fixed illustration."""

from __future__ import annotations

import argparse
import io
import json
from decimal import Decimal
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import seaborn as sns
from pydantic import BaseModel, ConfigDict, Field

BASE = Path(__file__).resolve().parents[1] / "docs/evidence/workstation"
INK = "#152f44"
TEXT = "#40586b"
TEAL = "#006957"
BLUE = "#315bb1"
RED = "#a73b15"


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    gross: Decimal = Field(ge=-100, le=100)
    costs: Decimal = Field(ge=0, le=100)


class _Example(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["synthetic-session-example-v1"]
    opening_usd: Decimal = Field(gt=0, le=1000)
    days: tuple[_Row, _Row, _Row, _Row]


def observations(source: Path) -> tuple[list[float], list[float]]:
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


def render(source: Path, output: Path) -> None:
    """Render the verified four-day example without replacing existing evidence."""
    returns, balances = observations(source)
    with (
        sns.axes_style(
            "whitegrid", rc={"grid.color": "#d7e2eb", "axes.edgecolor": "#d7e2eb"}
        ),
        sns.plotting_context("notebook"),
    ):
        fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.2))
        try:
            fig.subplots_adjust(
                left=0.083, right=0.965, top=0.722, bottom=0.232, wspace=0.425
            )
            fig.text(
                0.035,
                0.91,
                "One day can account for the entire gain",
                color=INK,
                fontsize=22,
                weight="bold",
            )
            fig.text(
                0.035,
                0.842,
                "Synthetic example   /   Four sessions   /   $500 starting cash"
                "   /   Each goal uses the balance at the open",
                color=TEXT,
                fontsize=12,
            )
            for axis, labels, values, title, unit, limits in (
                (
                    left,
                    ["Day 1", "Day 2", "Day 3", "Day 4"],
                    returns,
                    "Daily return after costs",
                    "Percent of opening equity",
                    (-3.7, 6.7),
                ),
                (
                    right,
                    ["Original", "Double costs", "Skip best day"],
                    balances,
                    "What remains across all four days?",
                    "Net profit or loss (USD)",
                    (-7, 33),
                ),
            ):
                palette = {
                    name: RED if x < 0 else (TEAL if i == 0 else BLUE)
                    for i, (name, x) in enumerate(zip(labels, values, strict=True))
                }
                sns.barplot(
                    x=values,
                    y=labels,
                    orient="h",
                    hue=labels,
                    palette=palette,
                    legend=False,
                    errorbar=None,
                    dodge=False,
                    saturation=1,
                    width=0.52,
                    ax=axis,
                )
                axis.axvline(0, color=TEXT, linewidth=1.2)
                axis.set(xlim=limits)
                axis.set_xlabel(unit, color=TEXT, fontsize=11, labelpad=9)
                axis.tick_params(axis="both", colors=TEXT, labelsize=11)
                axis.set_title(
                    title, fontsize=14, weight="bold", loc="left", color=INK, pad=14
                )
                for i, x in enumerate(values):
                    display = f"{abs(x):.2f}%" if axis is left else f"${abs(x):.2f}"
                    axis.annotate(
                        ("−" if x < 0 else "") + display,
                        (x, i),
                        xytext=(-5 if x < 0 else 5, 0),
                        textcoords="offset points",
                        ha="right" if x < 0 else "left",
                        va="center",
                        weight="bold",
                        color=INK,
                        fontsize=10.5,
                    )
                sns.despine(ax=axis, left=True, bottom=True)
            fig.text(
                0.035,
                0.09,
                "Day 2 started with $510. It took $25.50 to reach 5%. "
                "The other three days together lost $1.",
                parse_math=False,
                fontsize=12,
                weight="bold",
                color=INK,
            )
            fig.text(
                0.035,
                0.039,
                "No market data or fitted model. We doubled costs on the same fills "
                "in one check and removed Day 2 at the original costs in the other.",
                color=TEXT,
                fontsize=10.5,
            )
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=144, facecolor="white")
            with output.open("xb") as stream:
                stream.write(buffer.getbuffer())
        finally:
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(BASE / "session-check.json", parser.parse_args().output)


if __name__ == "__main__":
    main()
