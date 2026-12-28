"""Draw the December service reference from its public synthetic aggregates."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

REFERENCE = Path(__file__).resolve().parents[1] / "docs/evidence/qualification"
DIGEST = "42f3b2578ca6a8a76fdc5b7d971e82da0294b6d76087bbd14318ed34de02dee0"
LABELS = (
    "Cold start",
    "Steady, telemetry off",
    "Steady, telemetry on",
    "Largest response",
    "Saturated service",
    "Metrics requests",
    "Injected faults",
)


def render(source: Path, output: Path) -> None:
    """The captions describe this measurement only. Refuse a stale input."""
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != DIGEST:
        raise ValueError("review the measurement before changing the figure")
    rows = json.loads(payload)["scenarios"]
    data = pd.DataFrame(
        [
            {
                "Case": index + offset,
                "Percentile": percentile,
                "Time": row["latency_ms"][percentile],
            }
            for index, row in enumerate(rows)
            for percentile, offset in (("p50", -0.245), ("p95", 0), ("p99", 0.245))
        ]
    )
    counts = (
        pd.DataFrame(
            [row["status_counts"] for row in rows],
            columns=["200", "429", "400", "413", "503"],
        )
        .fillna(0)
        .astype(int)
    )
    sns.set_theme(context="notebook", style="whitegrid", font_scale=1.06)
    fig, (timing, outcome) = plt.subplots(
        1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.52, 1]}
    )
    try:
        fig.subplots_adjust(left=0.18, right=0.954, top=0.703, bottom=0.26, wspace=0.13)
        ink, muted = "#142c46", "#3a5368"
        fig.text(
            0.025,
            0.922,
            "SIGNAL FOUNDRY   /   LOCAL SERVICE TEST   /   DEC 2026",
            size=11,
            color="#086962",
            weight="bold",
        )
        fig.text(
            0.025,
            0.839,
            "The service turned away half the requests at saturation",
            color=ink,
            size=22,
            weight="bold",
        )
        fig.text(
            0.025,
            0.775,
            "24 requests succeeded, 24 received HTTP 429 and the "
            "separate health check still passed.",
            color=muted,
            size=13,
        )
        sns.scatterplot(
            data=data,
            x="Time",
            y="Case",
            hue="Percentile",
            style="Percentile",
            s=65,
            ax=timing,
            palette=["#007570", "#bf510c", "#50418d"],
        )
        timing.set_xscale("log")
        timing.set_yticks(
            range(len(rows)),
            [
                f"{label}   ({row['sample_count']})"
                for label, row in zip(LABELS, rows, strict=True)
            ],
        )
        timing.set_xlim(0.06, 110)
        timing.set_xticks(
            [0.1, 0.3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"]
        )
        timing.set(xlabel="Request time in milliseconds (log scale)", ylabel="")
        timing.legend(
            ncol=3, loc="upper left", bbox_to_anchor=(-0.01, -0.2), frameon=False
        )
        sns.heatmap(
            counts,
            cmap=sns.light_palette("#00675e", as_cmap=True),
            cbar=False,
            annot=True,
            fmt="d",
            linewidths=2,
            linecolor="white",
            ax=outcome,
            annot_kws={"weight": "bold", "fontsize": 12},
        )
        outcome.set(xlabel="Responses by HTTP status", ylabel="")
        outcome.tick_params(axis="y", labelleft=False)
        timing.set_ylim(len(rows) - 0.5, -0.5)
        timing.grid(axis="y", visible=False)
        fig.text(
            0.62,
            0.105,
            "Only the fault test returned 400, 413 or 503.",
            size=11,
            color=muted,
        )
        sns.despine(fig=fig)
        fig.text(
            0.025,
            0.049,
            "Local synthetic ASGI requests   •   Sample sizes in parentheses   "
            "•   macOS arm64   •   Python 3.13.11   •   No external network",
            size=10.6,
            color=muted,
        )
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=160, facecolor="white")
        with output.open("xb") as destination:
            destination.write(buffer.getbuffer())
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(REFERENCE / "service.json", args.output)


if __name__ == "__main__":
    main()
