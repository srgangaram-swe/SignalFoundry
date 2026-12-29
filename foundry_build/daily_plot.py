"""Render the complete daily sensitivity check from the published aggregates."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from foundry_build.return_plot import BASE, BLUE, GRAY, GREEN, INK

ORANGE = "#a44711"
LABELS = {
    "historical_mean": "Historical mean",
    "momentum_baseline": "Momentum baseline",
    "random_forest": "Forest, 24 trees",
}


def observations(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_bytes())
    if (
        payload["schema"] != "daily-sensitivity-1"
        or not payload["historical_only"]
        or payload["target_fraction"] != 0.05
    ):
        raise ValueError("Expected historical daily sensitivity evidence")
    rows = []
    holds = {}
    for group in payload["groups"]:
        days = group["rebalance_days"]
        long = group["strategy"] == "long_only_topk"
        title = "Long only" if long else "Long/short"
        if days not in holds:
            holds[days] = group["hold"]
            rows.append((f"{days}d   /   Equal-weight hold", "Hold", holds[days]))
        if (
            group["hold"] != holds[days]
            or group["sessions"] != {5: 1057, 20: 1042}[days]
        ):
            raise ValueError("Inconsistent passive control or calendar")
        for row in group["scores"]:
            model = row["model"]
            label = LABELS.get(model, model.capitalize())
            rows.append((f"{days}d   /   {title}   /   {label}", title, row))
    if len(rows) != 18 or any(r["days_at_target"] for _, _, r in rows):
        raise ValueError("Update the interpretation of the daily comparison")
    return pd.DataFrame(
        [
            dict(
                row=i,
                label=label,
                policy=title,
                net=100 * r["return_net"],
                low=100 * r["worst_day"],
                high=100 * r["best_day"],
            )
            for i, (label, title, r) in enumerate(rows)
        ]
    )


def render(source: Path, output: Path) -> None:
    data = observations(source)
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.8, 10.4))
    try:
        fig.subplots_adjust(
            top=0.811, left=0.283, bottom=0.165, right=0.974, wspace=0.115
        )
        fig.text(
            0.037,
            0.952,
            "SIGNAL FOUNDRY     /     DAILY RESEARCH     /     2014–2018",
            color=GREEN,
            weight="bold",
        )
        fig.text(
            0.037,
            0.902,
            "Holding the basket beat every model in this sample",
            fontsize=23,
            color=INK,
            weight="bold",
        )
        fig.text(
            0.037,
            0.859,
            "Each row covers a complete simulation after modeled costs. "
            "The daily range includes the best and worst session.",
            fontsize=13,
            color=GRAY,
        )
        for ax in (left, right):
            ax.set_ylim(17.7, -0.7)
            for row in [0, 11]:
                ax.axhspan(row - 0.48, row + 0.48, color="#e4f3ee", zorder=0)
            ax.axhline(10.5, color=GRAY, linewidth=1)
            ax.axvline(0, color=INK, linewidth=1)
            ax.grid(axis="y", visible=False)
            ax.set_yticks(data["row"])
            ax.tick_params(colors=GRAY, labelsize=10)
        colors = {"Hold": GREEN, "Long only": BLUE, "Long/short": ORANGE}
        sns.barplot(
            data=data,
            y="row",
            x="net",
            hue="policy",
            palette=colors,
            legend=False,
            dodge=False,
            orient="h",
            width=0.61,
            errorbar=None,
            ax=left,
        )
        left.set(
            yticklabels=data["label"],
            ylabel="",
            xlabel="Cumulative net return (%)",
            xlim=(-31, 65),
        )
        left.tick_params(axis="y", labelcolor=INK, labelsize=10.8)
        for i, value in enumerate(data["net"]):
            positive = value >= 0
            left.text(
                value + (0.9 if positive else -0.9),
                i,
                f"{value:.1f}",
                ha="left" if positive else "right",
                va="center",
                fontsize=10,
                color=INK,
            )
        ends = data.melt(
            id_vars=["row"], value_vars=["low", "high"], value_name="change"
        )
        sns.lineplot(
            data=ends,
            x="change",
            y="row",
            units="row",
            estimator=None,
            sort=False,
            color="#8096ad",
            linewidth=2.2,
            ax=right,
        )
        sns.scatterplot(
            data=ends,
            x="change",
            y="row",
            hue="variable",
            palette={"low": ORANGE, "high": GREEN},
            s=58,
            legend=False,
            ax=right,
            zorder=4,
        )
        right.axvline(5, linestyle="--", color=INK, linewidth=1.4)
        right.set(
            yticklabels=[],
            ylabel="",
            xlabel="Worst and best daily return (%)",
            xlim=(-5.1, 5.75),
            xticks=range(-5, 6),
        )
        right.set_title(
            "No day reached 5%", color=INK, fontsize=13, weight="bold", pad=12
        )
        left.set_title(
            "The 5d and 20d schedules end on different dates",
            color=INK,
            fontsize=12,
            weight="bold",
            pad=12,
        )
        sns.despine(fig=fig, left=True)
        fig.text(
            0.037,
            0.087,
            "5d and 20d refer to rebalancing every five or twenty sessions. "
            "The passive basket buys once and exits with the matched group.",
            color=GRAY,
        )
        fig.text(
            0.037,
            0.056,
            "Both begin Jan 9, 2014. The 5d runs end Mar 22, 2018 (1,057 sessions). "
            "The 20d runs end Mar 1, 2018 (1,042 sessions).",
            color=GRAY,
        )
        fig.text(
            0.037,
            0.025,
            "WIKI sample   /   Nine non-benchmark stocks   /   "
            "17 expanding folds   /   Seed 42   /   "
            "Exploratory historical simulation   /   Selection bias remains",
            color=GRAY,
            fontsize=10,
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=126, facecolor="white")
        with output.open("xb") as stream:
            stream.write(buf.getbuffer())
    finally:
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(BASE / "daily.json", p.parse_args().output)


if __name__ == "__main__":
    main()
