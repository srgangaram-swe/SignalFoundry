"""Draw one invented week of the put rule. Reads no market data and no file.

python -I docs/evidence/puts/render.py NEW.png
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from signal_foundry.trading.put_rule import (  # noqa: E402
    Put,
    expiry_after,
    sell,
    strike_for,
    value,
    years,
)

INK, MUTED = "#172E45", "#435E73"
PUT, COIN = "Sell the put, backed by cash", "Hold the coin"
COLORS = {PUT: "#075EAB", COIN: "#B44912"}
SPOT, VOLATILITY, DISCOUNT = 100.0, 0.5, 0.03  # Invented.


def week() -> tuple[pd.DataFrame, float]:
    """Return both accounts' change for each price at delivery, and the strike."""
    friday = date(2030, 1, 4)
    sold = datetime(2030, 1, 5, 4, tzinfo=UTC)
    expiry = expiry_after(friday)
    assert expiry - sold == timedelta(days=6, hours=4)
    left = years(sold, expiry)
    put = Put("INVENTED", strike_for(SPOT, left, VOLATILITY), expiry)
    premium = value(SPOT, put.strike, left, VOLATILITY - DISCOUNT)
    sale = sell(put, sold, SPOT, premium, 1000)
    assert sale is not None
    rows = []
    for move in range(-50, 21):
        end = 1000 + sale.income - sale.cost(SPOT + move)
        rows.append({"move": move, "kind": PUT, "change": end / 10 - 100})
        rows.append({"move": move, "kind": COIN, "change": float(move)})
    return pd.DataFrame(rows), put.strike - SPOT


def render(target: Path) -> None:
    data, strike = week()
    mine = data[data.kind == PUT].set_index("move").change
    sns.set_theme(
        context="paper",
        style="white",
        font="DejaVu Sans",
        rc={"text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED},
    )
    fig = plt.figure(figsize=(11, 6.6), facecolor="white")
    ax = fig.add_axes((0.085, 0.17, 0.87, 0.6))
    fig.text(0.04, 0.935, "INVENTED EXAMPLE, ONE WEEK", size=10.5, color=MUTED)
    title = (
        f"The most this put can earn is {mine[20]:.1f}%."
        f" If the coin halves, it loses {-mine[-50]:.0f}%"
    )
    fig.text(0.04, 0.868, title, size=18, weight="bold")
    sns.lineplot(
        data=data, x="move", y="change", hue="kind", palette=COLORS, lw=2.2, ax=ax
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.01, 1.13),
        ncols=2,
        frameon=False,
        fontsize=11.5,
    )
    ax.axhline(0, color=MUTED, lw=1)
    ax.axvline(strike, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(strike + 0.6, -47, "Strike", size=11, color=MUTED)
    for move, up in ((-50, 1.5), (-30, 1.5), (20, -4.3)):
        ax.plot(move, mine[move], "o", ms=8, color=COLORS[PUT], mec="white", mew=2)
        text = f"{mine[move]:+.1f}%"
        ax.text(move - 0.9, mine[move] + up, text, size=11.5, ha="right")
    ax.set(xlim=(-56, 21), ylim=(-52, 22))
    ax.set_xlabel(
        "Change in the coin's price from sale to delivery", size=11.5, labelpad=8
    )
    ax.set_ylabel("Change in the account", size=11.5)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda x, _: f"{x:+.0f}%" if x else "0%")
    ax.tick_params(length=0, labelsize=10.5)
    ax.grid(axis="y", color="#DFE6EC", lw=0.8)
    sns.despine(ax=ax, left=True, bottom=True)
    note = (
        "Model prices: 50% yearly volatility, sold 3 points lower, strike at delta"
        " 0.25, with fees. A real crash also moves the volatility and the price."
    )
    fig.text(0.04, 0.035, note, size=9.5, color=MUTED)
    with target.open("xb") as file:
        fig.savefig(file, format="png", dpi=150, metadata={"Software": None})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    render(Path(sys.argv[1]))
