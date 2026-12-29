"""Frozen inputs, malformed associations and the isolated text scorer."""

import hashlib
from datetime import UTC, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from pydantic import ValidationError

from foundry_build import policy_text as text
from foundry_build.policy_fixture import make_fixture
from signal_foundry.boundary import FoundryError, encode
from signal_foundry.trading.policy_lab import panel
from signal_foundry.trading.policy_lab.plan import Plan, read_plan


def test_panel_dates_hashes_and_duplicate_symbols(tmp_path):
    path = make_fixture(tmp_path / "demo")
    plan = read_plan(path)
    with pytest.raises(FileExistsError):
        make_fixture(path.parent)
    for changed in (
        {"days": plan.days[::-1]},
        {"days": (*plan.days[:-1], "2025-03-15")},
        {"days": (*plan.days[:-1], "2025-02-31")},
        {"test_days": True},
        {"test_days": 5},
        {"digests": plan.digests[1:]},
        {"symbols": plan.symbols[:4] + ("DEMOA",)},
        {"symbols": plan.symbols[:4] + ("../unsafe",)},
        {"event_model": None},
        {"event_model": "distilbert-sst2-714eb0fa"},
        {"source": "historical"},
        {"vendor": "external"},
    ):
        with pytest.raises(ValidationError):
            Plan.model_validate({**plan.wire(), **changed})
    bars, items = panel.inputs(path.parent, plan)
    assert len(items) == 10 and bars.shape == (10, 5, 390, 5)
    with (path.parent / "DEMOA.csv").open("ab") as f:
        f.write(b"x")
    with pytest.raises(FoundryError, match="policy_digest"):
        panel.inputs(path.parent, plan)
    path.write_bytes(b"{}")
    with pytest.raises(FoundryError, match="policy_plan"):
        read_plan(path)
    path.unlink()
    path.symlink_to(path.parent / "DEMOA.csv")
    with pytest.raises(FoundryError, match="resource_unavailable"):
        read_plan(path)


def test_bad_and_missing_minutes():
    start = "2025-02-24"
    row = f"{start},1,1,2,0.1,1,42"

    def parse(lines):
        return panel._read_series(lines.encode(), {start: 0})

    for body in (
        row,
        row + "\n" + row,
        row.replace(",1,", ",390,", 1),
        row.replace("02-24", "02-23"),
        row + ",",
        row.replace("0.1", "1.5"),
        row.replace("42", "12.2"),
        row.replace("0.1", "0"),
        row.replace("0.1", "nan"),
        row.replace("0.1", "1e-2"),
        row.replace("0.1", "0.000000001"),
        row.replace(",1,", ",-1,", 1),
    ):
        with pytest.raises(ValueError):
            parse(body if body == row else panel.HEADER + "\n" + body)
    data = parse(
        panel.HEADER
        + "\n"
        + row
        + "\n"
        + row.replace(",1,", ",2,", 1).replace("42", "0")
    )
    assert np.isnan(data[0, 0]).all() and np.isnan(data[0, 2]).all()
    assert list(data[0, 1]) == [1, 2, 0.1, 1, 42]


def test_hash_matched_bad_event_data(tmp_path):
    path = make_fixture(tmp_path / "demo")
    p = read_plan(path)
    item = panel.inputs(path.parent, p)[1][0].wire()
    for bad in (
        [],
        [item, item],
        [{**item, "tone": 1.2}],
        [{**item, "tone": False}],
        [{**item, "created": "2025-03-03"}],
        [{**item, "symbol": "ABSENT"}],
        [{**item, "text": "never accept an article"}],
        [{**item, "updated": "2027-05-11T11:40:00Z"}],
        [{**item, "updated": "2025-01-20T11:40:00Z"}],
    ):
        body = encode(bad)
        (path.parent / "events.json").write_bytes(body)
        changed = p.model_copy(
            update={"event_digest": hashlib.sha256(body).hexdigest()}
        )
        with pytest.raises(FoundryError, match="policy_data"):
            panel.inputs(path.parent, changed)


def test_revisions_lag_count_without_tone_and_24h_expiry():
    at = panel.instant("2025-06-11", 16).astimezone(UTC)
    minute = timedelta(minutes=1)
    a = panel.Event(
        key="e" * 64, symbol="TEST", created=at - 20 * minute, updated=at, tone=0.8
    )
    b = a.model_copy(update={"key": "d" * 64, "tone": None})
    c = a.model_copy(update={"key": "c" * 64, "tone": -0.4, "updated": at + minute})
    moments = (
        at,
        at + 4 * minute,
        at + 5 * minute,
        at + 6 * minute,
        at + 1445 * minute,
        at + 1446 * minute,
    )
    actual = panel.signals((c, b, a), ("TEST", "OTHER"), moments)
    np.testing.assert_allclose(actual[:, 0, 2], [0, 0, 0.8, 0.2, -0.4, 0])
    np.testing.assert_allclose(np.expm1(actual[:, 0, 0]), [0, 0, 2, 3, 1, 0])
    np.testing.assert_allclose(np.expm1(actual[:, 0, 1]), [0, 0, 1, 2, 1, 0])
    assert np.count_nonzero(actual[:, 1]) == 0


def test_company_filter_and_pinned_bytes(tmp_path):
    assert text.eligible("F", True, "Ford reports sales")
    assert text.eligible("F", True, "$F cuts production")
    assert text.eligible("BAC", True, "bank of  America")
    assert not text.eligible("F", True, "Oxford shares rise")
    assert not text.eligible("F", True, "$FB and $FO")
    assert not text.eligible("F", False, "Ford and Bank of America")
    with pytest.raises(ValueError):
        text.eligible("BAD", True, "New")
    p = tmp_path / "bytes"
    p.write_bytes(b"expected")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert text._verified(p, digest, 8) == b"expected"
    with pytest.raises(ValueError):
        text._verified(p, digest, 7)
    with pytest.raises(ValueError):
        text._verified(p.parent, digest, 8)
    with pytest.raises(ValueError):
        text._verified(p, "0" * 64, 8)


def test_local_classifier_and_malformed_logits(tmp_path, monkeypatch):
    tokens = Mock()
    tokens.encode.side_effect = lambda t: SimpleNamespace(
        ids=[101] + [17] * len(t) + [102]
    )
    model = Mock()
    model.run.return_value = [np.array([[-2.0, 1.0], [1.0, -2.0]])]
    app = Mock()
    app.Tokenizer.from_str.return_value.compile.return_value = tokens
    app.InferenceSession.return_value = model
    with (
        patch.object(text, "_verified", return_value=b"data"),
        patch.object(text, "import_module", return_value=app),
    ):
        answer = text.score(tmp_path, ["a", "b" * 256])
    expected = (np.exp(1) - np.exp(-2)) / (np.exp(1) + np.exp(-2))
    assert answer == pytest.approx([expected, -expected])
    assert app.InferenceSession.call_args.kwargs["providers"] == [
        "CPUExecutionProvider"
    ]
    columns = model.run.call_args.args[1]
    assert columns["input_ids"].shape == (2, 128)
    assert list(columns["attention_mask"].sum(axis=1)) == [3, 128]
    assert list(columns["input_ids"][:, -1]) == [0, 102]
    assert text.score(tmp_path, []) == []
    with pytest.raises(ValueError, match="budget"):
        text.score(tmp_path, ["x"] * 20_001)
    monkeypatch.setattr(text, "_load", lambda f: (tokens, model))
    with pytest.raises(ValueError, match="Invalid text"):
        text.score(tmp_path, [" "])
    for bad in (np.zeros(2), np.full((1, 2), np.nan)):
        model.run.return_value = [bad]
        with pytest.raises(ValueError, match="classification"):
            text.score(tmp_path, ["a"])
    tokens.encode.side_effect = None
    tokens.encode.return_value.ids = [111, 100, 103]
    with pytest.raises(ValueError, match="framing"):
        text.score(tmp_path, ["a"])
