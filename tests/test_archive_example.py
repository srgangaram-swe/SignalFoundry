"""Reproduce the archive figure's inputs with actual, temporary SQLite files."""

import hashlib
import json
from pathlib import Path

from docs.evidence.archive.collect import collect

ROOT = Path(__file__).resolve().parents[1] / "docs/evidence/archive"


def test_retained_cutoffs_agree_with_the_counterfactual_reads():
    raw = (ROOT / "outcomes.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert f'EXPECTED = "{digest}"' in (ROOT / "render.py").read_text()
    assert (ROOT / "timeline.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    expected = json.loads(raw)
    assert collect() == expected
    first, fix, final, replay = expected["cutoffs"]
    assert first["close"] == [None, 101, None, 103, 106, None]
    assert fix["close"] == [102, 101, 104, 97, 106, None]
    assert final["close"] == replay["close"] == [102, 101, 104, 97, 106, 105]
    assert first["versions_at_1100"] == [103]
    assert expected["before_correction"]["as_of_ms"] + 1 == fix["as_of_ms"]
    assert expected["before_correction"]["versions_at_1100"] == [103]
    assert replay["versions_at_1100"] == [103, 97]
    assert replay["receipt_ms"] == final["receipt_ms"]
    events = expected["event_ms"]
    for row in expected["cutoffs"]:
        cells = zip(events, row["close"], strict=True)
        assert row["missing_ms"] == [time for time, value in cells if value is None]
    attempts = expected["attempts"]
    assert [a["replay"] for a in attempts] == [False, False, False, True]
    assert attempts[3]["first_receipt_ms"] == attempts[0]["attempt_ms"]
    assert attempts[3]["file_sha256"] == attempts[0]["file_sha256"]
