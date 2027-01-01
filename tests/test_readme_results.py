"""Keep the public summary tied to the released, aggregate evidence."""

import json
import re
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_historical_summary_matches_the_published_windows():
    readme = (ROOT / "README.md").read_text()
    reference = "docs/evidence/crypto/results.json"
    source = json.loads((ROOT / reference).read_text())
    results = readme.split("## Backtest and paper results")[1]
    section = results.split("**Paper trading")[0]
    start, end = map(date.fromisoformat, source["evaluation"])
    assert source["kind"] == "historical simulation"
    assert start == date(2023, 1, 1) and end == date(2026, 12, 28)
    assert f"{source['calendar_days']:,} evaluation days" in section
    assert source["calendar_days"] == (end - start).days + 1
    assert f"{(end - date(2025, 1, 1)).days + 1} days" in section
    normalized = " ".join(section.split())
    side = source["base_cost_bps_per_side"] / 100
    assert f"charge {side:.2f}% on each purchase and sale." in normalized
    assert len(source["rules"]) == 6 and "covers six rules" in normalized
    assert (
        "| Historical simulation | 2025 | 2026 to Dec 28 | "
        "Worst drawdown, 2023 to Dec 28, 2026 |" in normalized
    )
    assert "(https://creativecommons.org/licenses/by-nc-sa/4.0/)" in section
    assert reference in section and "CC BY-NC-SA 4.0" in section
    rules = {r["label"]: r for r in source["rules"]}
    first, second = rules["Weekly trend"]["calendar_returns_pct"][-2:]
    compound = first + second + first * second / 100
    assert f"The weekly rule gained about {compound:.1f}%" in section
    assert f"A {first:.1f}% gain in 2025" in section
    for name in ("Weekly trend", "Daily Bitcoin", "Hold Bitcoin"):
        rule = rules[name]
        values = [*rule["calendar_returns_pct"][-2:], rule["max_drawdown_pct"]]
        cells = " | ".join(f"{v:+.1f}%".replace("-", "−") for v in values)
        label = "Daily Bitcoin trend" if name == "Daily Bitcoin" else name
        assert f"| {label} | {cells} |" in section
    assert source["cash_annual_pct"] == 0
    assert "| Cash at zero interest | 0% | 0% | 0% |" in section


def test_forward_summary_has_a_dated_status_and_no_imputed_return():
    readme = (ROOT / "README.md").read_text()
    paper = readme.split("**Paper trading, ")[1].split("A local [status report]")[0]
    stamp, observation = paper.split(".**", 1)
    observed = datetime.strptime(stamp, "%B %d, %Y").date()
    assert date(2027, 1, 1) <= observed <= datetime.now(UTC).date()
    assert "no completed 42-day forward" in observation
    assert "missing observations" in observation
    assert not re.search(
        r"\d\s*(?:%|bps?\b|basis\s+points?\b|percent\b)", observation, re.I
    )
    assert "docs/crypto-study.md#how-to-judge-the-next-42-days" in observation
    assert (
        "A local [status report](docs/crypto-paper.md#what-status-can-tell-you)"
        in readme
    )


def test_comparison_keeps_every_candidate_and_the_selected_rules():
    guide = (ROOT / "docs/strategy-tools.md").read_text()
    reference = "docs/evidence/tools/results.json"
    source = json.loads((ROOT / reference).read_text())
    assert len(source["rules"]) == 13
    assert len(source["chosen"]) == 3
    assert set(source["chosen"]) <= source["rules"].keys()
    assert not source["passed"]
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert f"({reference.removeprefix('docs/')})" in guide
    assert "(docs/strategy-tools.md)" in readme
    for key in ("source", "terms"):
        assert f"({source[key]})" in guide
    assert source["license"] == "CC BY-NC-SA 4.0" and source["license"] in guide
    assert source["periods"] == {
        "choice": ["2020-01-01", "2022-12-31"],
        "later": ["2023-01-01", "2026-12-28"],
    }
    assert source["cost_per_side"] == {"bitcoin_and_ether": 0.004, "other_coins": 0.006}
    header = "| Rule | Selection | Later | Sortino | Worst fall | 2× cost | Day late |"
    rows = guide.split(header)[1].strip().split("\n\n", 1)[0].splitlines()[1:]
    expected = []
    for name, run in source["rules"].items():
        label = f"**{name}**" if name in source["chosen"] else name
        first, second = run["choice"], run["later"]
        expected.append(
            f"| {label} | {first['annual_growth_pct']:.1f}% | "
            f"{second['annual_growth_pct']:.1f}% | {second['sortino']:.3f} | "
            f"{second['worst_drawdown_pct']:.1f}% | "
            f"{second['annual_growth_at_double_cost_pct']:.1f}% | "
            f"{second['annual_growth_a_day_late_pct']:.1f}% |"
        )
    assert sorted(rows) == sorted(expected)
    base = source["rules"]["Daily Bitcoin trend"]["later"]
    switch = source["rules"]["Trend, in Ether while it leads Bitcoin"]["later"]
    assert switch["sortino"] < base["sortino"]
    assert switch["annual_growth_pct"] > base["annual_growth_pct"]
    stress = "annual_growth_at_double_cost_pct"
    assert switch[stress] < base[stress]
    assert (
        f"raised annual growth from {base['annual_growth_pct']:.1f}% "
        f"to {switch['annual_growth_pct']:.1f}%" in readme
    )
    assert (
        f"Daily Bitcoin earned {base[stress]:.1f}% a year and the switching rule "
        f"earned {switch[stress]:.1f}%." in readme
    )


def test_carry_is_separate_and_uses_the_right_costs_and_windows():
    guide = (ROOT / "docs/strategy-tools.md").read_text()
    source = json.loads((ROOT / "docs/evidence/tools/results.json").read_text())
    study = source["carry"]
    assert study["cost_per_side"] == {
        "coin": 0.004,
        "contract": 0.001,
        "monthly_split": 0.005,
    }
    for period, unit in [("whole", "days"), ("recent", "weeks")]:
        run = study[period]
        first, last = (date.fromisoformat(run[k]) for k in ["first", "last"])
        duration = (last - first).days + 1
        assert duration == run[unit] * (7 if unit == "weeks" else 1)
        dates = (
            f"{first:%b} {first.day}, {first.year} to {last:%b} {last.day}, {last.year}"
        )
        assert (
            f"| {dates} | {run[unit]:,} {unit} | {run['annual_growth_pct']:.1f}% "
            f"| {run['worst_drawdown_pct']:.1f}% |" in guide
        )
