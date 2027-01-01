"""Recreate the historical comparison from six historical aggregate rows.

Install the versioned documentation tools separately from the application.
Only the adjacent, checksum-pinned JSON is read. The output must be new.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

EXPECTED = "4a14f9ad30232be5a56db604e4091a31c158f0fa5a267ef3ddcd04cdb6f3e60f"
INK, MUTED = "#172E45", "#435E73"
COLORS = {"2025": "#075EAB", "2026": "#B44912"}


def calendar() -> pd.DataFrame:
    """Both recent returns are rounded to 0.1 percentage point by the study."""
    content = Path(__file__).with_name("results.json").read_bytes()
    if hashlib.sha256(content).hexdigest() != EXPECTED:
        raise ValueError("Review the source totals before changing this comparison.")
    records = []
    for index, rule in enumerate(json.loads(content)["rules"]):
        first, second = rule["calendar_returns_pct"][-2:]
        together = first + second + first * second / 100
        for year, value, offset in (("2025", first, -0.13), ("2026", second, 0.13)):
            records.append(
                dict(
                    strategy=rule["label"],
                    year=year,
                    position=index + offset,
                    change=value,
                    together=together,
                )
            )
    return pd.DataFrame(records)


def render() -> bytes:
    """Pair annual marks on a common scale with the approximate compound return."""
    data = calendar()
    sns.set_theme(
        context="paper",
        style="white",
        font="DejaVu Sans",
        rc={"axes.spines.top": False, "axes.spines.right": False, "text.color": INK},
    )
    fig = plt.figure(figsize=(13.8, 7.65), facecolor="white")
    ax = fig.add_axes([0.222, 0.222, 0.503, 0.539])
    fig.text(
        0.043,
        0.933,
        "CRYPTO   /   HISTORICAL SIMULATION",
        size=11,
        weight="bold",
        color=MUTED,
    )
    fig.text(
        0.043,
        0.862,
        "None of the six rules gained in both years",
        size=25,
        weight="bold",
    )
    fig.text(
        0.043,
        0.809,
        "The weekly rule gave back most of its 2025 gain. "
        "The daily Bitcoin rule lost money in both periods.",
        size=13.5,
    )
    sns.scatterplot(
        data=data,
        x="change",
        y="position",
        hue="year",
        style="year",
        palette=COLORS,
        markers={"2025": "o", "2026": "D"},
        s=97,
        linewidth=1,
        edgecolor="white",
        ax=ax,
        legend=False,
        zorder=4,
    )
    ax.set(xlim=(-50, 16), ylim=(5.58, -0.83), ylabel="", xlabel="")
    ax.set_xticks(range(-50, 11, 10), [f"{n}%" for n in range(-50, 11, 10)], size=11.6)
    ax.set_yticks(range(6), data.strategy.unique(), size=12.5, color=INK)
    ax.tick_params(axis="both", length=0, pad=10)
    ax.grid(axis="x", color="#DFE6EC", linewidth=0.85)
    ax.axvline(0, color=MUTED, lw=1.35, zorder=2)
    sns.despine(ax=ax, bottom=True, left=True)
    for y in (0.5, 1.5, 2.5, 3.5, 4.5):
        ax.axhline(y, xmin=-0.355, xmax=1.47, color="#E3E9EF", lw=0.9, clip_on=False)
    label = dict(
        transform=ax.get_yaxis_transform(), ha="right", va="center", clip_on=False
    )
    ax.text(0.0, -0.642, "Strategy", color=MUTED, size=11.5, weight="bold", **label)
    ax.text(
        0.419,
        -0.642,
        "Net return in each year",
        color=MUTED,
        size=11.5,
        weight="bold",
        **label,
    )
    for x, tag, color in [
        (1.112, "2025", COLORS["2025"]),
        (1.27, "2026*", COLORS["2026"]),
        (1.457, "Both*", INK),
    ]:
        ax.text(x, -0.642, tag, color=color, size=12.2, weight="bold", **label)
    for index, (_, rows) in enumerate(data.groupby("strategy", sort=False)):
        first, second = rows.change
        for x, n, color in [
            (1.112, first, COLORS["2025"]),
            (1.27, second, COLORS["2026"]),
            (1.457, rows.together.iloc[0], INK),
        ]:
            ax.text(
                x,
                index,
                f"{n:+.1f}%",
                color=color,
                size=12.5,
                weight="bold" if color == INK else "normal",
                **label,
            )
    fig.text(
        0.043,
        0.124,
        "Blue circles   2025",
        color=COLORS["2025"],
        weight="bold",
        size=11.7,
    )
    fig.text(
        0.216,
        0.124,
        "Orange diamonds   2026*",
        color=COLORS["2026"],
        weight="bold",
        size=11.7,
    )
    fig.text(
        0.473, 0.124, "Cash earned 0%. Each purchase and sale cost 0.40%.", size=11.7
    )
    fig.text(
        0.043,
        0.063,
        "* Through Dec 28, 2026. The two periods total 727 days. "
        "Combined returns use rounded annual figures and are approximate.",
        size=11.2,
        color=MUTED,
    )
    output = BytesIO()
    fig.savefig(output, format="png", dpi=154, metadata={"Software": "Signal Foundry"})
    plt.close(fig)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    png = render()
    with path.open("xb") as stream:
        stream.write(png)
