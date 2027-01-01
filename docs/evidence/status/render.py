"""Draw the two release schedules from reviewed, aggregate test outcomes."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

INPUTS = {
    "parent": "9ea8d8dc252b2cbee1e69fd93494ac67b3a8171f17867cd73bf96768597dfa27",
    "current": "d373bd5b4fa8bd3cb78b217a935219d3b46767b10fa07288de67b138a72ceb84",
}
ROWS = {
    "fill": "Purchase fills",
    "absent": "Order goes missing",
    "late": "Late fill arrives",
    "decision": "Decision and holds",
}
INK = "#122D43"


def load(name):
    raw = Path(__file__).with_name(f"{name}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUTS[name]:
        raise ValueError("Review the new schedule before publishing its figure")
    return json.loads(raw)


def panel(axis, data, title):
    rows = [data["before_select"][action] for action in ROWS]
    codes = {"before": 0, "after": 1, "mixed": 2}
    cells = [[codes[s] for s in row] for row in rows]
    mixed = sum(s == "mixed" for row in rows for s in row)
    sns.heatmap(
        cells,
        ax=axis,
        annot=rows,
        fmt="",
        cbar=False,
        vmin=0,
        vmax=2,
        cmap=sns.color_palette(["#E2EBF1", "#97DBD2", "#FFD19F"]),
        xticklabels=list(range(1, 7)),
        yticklabels=list(ROWS.values()),
        linewidths=3,
        linecolor="white",
        annot_kws={"color": INK, "fontsize": 12},
    )
    axis.set_title(
        f"{title}    /    {mixed} mixed reports in 24 checks",
        loc="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
        pad=11,
    )
    axis.tick_params(axis="both", length=0, colors=INK, labelsize=12, pad=8)
    axis.tick_params(axis="y", labelrotation=0)


def draw():
    parent, current = (load(name) for name in INPUTS)
    if parent["environment"] != current["environment"]:
        raise ValueError("Use the same reference environment")
    system, machine, python, sqlite = current["environment"]
    sns.set_theme(context="notebook", style="white", font="DejaVu Sans")
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 7.45))
    fig.subplots_adjust(left=0.225, right=0.967, bottom=0.203, top=0.791, hspace=0.55)
    fig.text(
        0.038,
        0.93,
        "Did the report describe one committed state?",
        weight="bold",
        color=INK,
        size=21,
    )
    fig.text(
        0.04,
        0.877,
        "A writer committed just before each numbered read. One run per cell.",
        color=INK,
        size=12,
    )
    panel(axes[0], parent, "Separate reads")
    panel(axes[1], current, "One snapshot")
    fig.text(
        0.04,
        0.117,
        "Before and after match real states. Mixed combines parts of both.",
        size=12,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.072,
        "Reads 1 to 6 follow each version’s own query order. The fields differ.",
        size=11,
        color=INK,
    )
    fig.text(
        0.04,
        0.028,
        f"Invented records   /   48 fixed schedules   /   {system} {machine}   /   "
        f"Python {python}   /   SQLite {sqlite} WAL",
        size=10,
        color="#3E586C",
    )
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160, facecolor="white")
    plt.close(fig)
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = draw()
    with args.output.open("xb") as file:
        file.write(payload)
