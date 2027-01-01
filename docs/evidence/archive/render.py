"""Plot which invented hourly closes were available at four receipt cutoffs."""

import argparse
import json
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap

EXPECTED = "fe1351dd5eb8617bc9612f43e5d469a52db4b5671d91c14a162d8037c945c2fe"
INK, SUB = "#142F45", "#455C70"
TINTS = ["#EEF1F4", "#D8EAFB", "#BDE8DE", "#FFD49E"]


def time_label(stamp):
    return datetime.fromtimestamp(stamp / 1000, tz=UTC).strftime("%H:%M")


def shade(row, first, index):
    value = row["close"][index]
    if value is None:
        return 0
    initial = first["close"][index]
    if initial is None:
        return 2
    return 1 if value == initial else 3


def figure(data):
    rows = data["cutoffs"]
    stamps = [time_label(t) for t in data["event_ms"]]
    notes = ["First file", "Correction", "Last gap filled", "Old file replayed"]
    names = [
        f"{time_label(r['as_of_ms'])}   {n}" for r, n in zip(rows, notes, strict=True)
    ]
    cells = [[shade(row, rows[0], col) for col in range(len(stamps))] for row in rows]
    labels = [["Gap" if x is None else str(x) for x in row["close"]] for row in rows]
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
    fig = plt.figure(figsize=(11.6, 6.6), facecolor="white")
    fig.text(
        0.048,
        0.933,
        "DATA HISTORY     /     INVENTED EXAMPLE",
        color="#006654",
        size=11,
        weight="bold",
    )
    fig.text(
        0.048, 0.848, "What did the collector know at 14:00?", size=24, weight="bold"
    )
    fig.text(
        0.048,
        0.784,
        "At 14:00 the 11:00 candle showed 103. The correction to 97 first arrived at 14:10.",
        size=14,
        color=SUB,
    )
    ax = fig.add_axes([0.286, 0.285, 0.665, 0.377])
    sns.heatmap(
        cells,
        annot=labels,
        fmt="",
        cmap=ListedColormap(TINTS),
        vmin=-0.5,
        vmax=3.5,
        cbar=False,
        linewidths=3,
        linecolor="white",
        ax=ax,
        annot_kws={"size": 15, "weight": "bold", "color": INK},
        xticklabels=stamps,
        yticklabels=names,
    )
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=6, labelsize=12)
    ax.set_yticklabels(names, rotation=0)
    fig.text(0.275, 0.723, "As of (UTC)", size=11.5, weight="bold", ha="right")
    fig.text(
        0.291,
        0.723,
        "Hourly candle start (UTC)   /   Closing price in invented units",
        size=11.5,
        weight="bold",
    )
    for i, (label, x) in enumerate(
        zip(
            ["No receipt", "Original close", "Gap filled", "Corrected close"],
            [0.064, 0.276, 0.524, 0.735],
            strict=True,
        )
    ):
        fig.text(
            x,
            0.206,
            label,
            size=11.5,
            bbox={"facecolor": TINTS[i], "edgecolor": "none", "pad": 5},
        )
    fig.text(
        0.048,
        0.115,
        "Replaying the first file left the correction in place. Reopening the archive reproduced all four rows.",
        size=12.4,
        weight="bold",
    )
    fig.text(
        0.048,
        0.052,
        "January 1, 2024 UTC   /   6 candles   /   3 distinct files   /   1 replay   /   Local SQLite, no exchange data",
        size=11,
        color=SUB,
    )
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New PNG file")
    args = parser.parse_args()
    raw = Path(__file__).with_name("outcomes.json").read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Review the outcome changes before updating the figure")
    image = figure(json.loads(raw))
    with args.output.open("xb") as file:
        file.write(image)
