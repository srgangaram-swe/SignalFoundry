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
    assert f"{source['base_cost_bps_per_side'] / 100:.2f}%" in section
    assert "| Historical simulation | 2025 | 2026 to Dec 28 |" in section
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
    assert not re.search(r"\d\s*%", observation)
    assert "docs/crypto-study.md#how-to-judge-the-next-42-days" in observation
