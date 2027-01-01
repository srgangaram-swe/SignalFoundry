"""Render the five offline builds. Use the isolated documentation environment."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

HASH = "3f8ed8e7fe55b562dbdf2a4a81b48b966d890ee75f10915ba998d444ff6e59f4"
INK, MUTED = "#132E42", "#425C6F"


def compare() -> np.ndarray:
    """Compare each ordered layer, including its compression, with its peer."""
    data = Path(__file__).with_name("build-days.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != HASH:
        raise ValueError("Review changed image inputs before drawing.")
    first, second, left, right, fault = json.loads(data)["builds"]
    return np.array(
        [
            [a != b for a, b in zip(x["layers"], y["layers"], strict=True)]
            for x, y in [(first, second), (left, right), (left, fault)]
        ]
    )


def render() -> bytes:
    """Produce an accessible layer map. Labels also carry the color meaning."""
    sns.set_theme(style="white", font="DejaVu Sans")
    changes = compare()
    fig = plt.figure(figsize=(12.5, 4.8), facecolor="white")
    ax = fig.add_axes((0.25, 0.29, 0.728, 0.42))
    sns.heatmap(
        changes.astype(int),
        ax=ax,
        cmap=sns.color_palette(["#E7F2F4", "#99410C"]),
        vmin=0,
        vmax=1,
        annot=np.where(changes, "Changed", "Same"),
        annot_kws={"fontsize": 11, "weight": "bold"},
        fmt="",
        linewidths=2.2,
        linecolor="white",
        cbar=False,
        xticklabels=[f"Layer {i}" for i in range(1, 9)],
        yticklabels=["Original recipe", "Corrected recipe", "One source file edited"],
    )
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=10, labelcolor=INK)
    ax.tick_params(axis="y", labelsize=12, labelrotation=0)
    ax.tick_params(axis="x", labelsize=11, labelrotation=0)
    fig.text(
        0.027,
        0.88,
        "Two image layers depended on the build date",
        color=INK,
        weight="bold",
        size=21,
    )
    fig.text(
        0.027,
        0.812,
        "We set the guest clocks to January 1 and 2, 2027. "
        "The corrected archives match byte for byte.",
        size=13,
        color=MUTED,
    )
    fig.text(
        0.027,
        0.183,
        "The last row compares the corrected January 1 build with a deliberate "
        "edit. Only layer 5 changed.",
        color=INK,
        weight="bold",
        size=12,
    )
    fig.text(
        0.027,
        0.083,
        "Five offline Linux amd64 builds  /  Two UTC dates  /  "
        "BuildKit 0.32.2  /  Same dependency layer",
        color=MUTED,
        size=11,
    )
    output = BytesIO()
    fig.savefig(output, format="png", dpi=144, metadata={"Software": "Signal Foundry"})
    plt.close(fig)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    destination = parser.parse_args().output
    png = render()
    with destination.open("xb") as stream:
        stream.write(png)
