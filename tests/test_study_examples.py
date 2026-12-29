"""No chart can silently substitute historical receipts or omit failed entries."""

import hashlib
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest
from pydantic import ValidationError

from foundry_build import policy_history, study_examples
from foundry_build.study_charts import _hindsight, draw
from foundry_build.study_examples import PUBLIC, Examples, Flow
from signal_foundry.boundary import encode

EXAMPLE = PUBLIC / "studies.json"


def test_figure_input_and_costs_are_complete(tmp_path):
    example = Examples.model_validate_json(EXAMPLE.read_bytes())
    assert len(example.morning) == 15 and len(example.timing) == 30
    assert len(example.forecasts) == 14
    assert 0 < example.scheduled_ceiling < example.shared_ceiling < 50
    assert all(
        d.scheduled < d.flexible and d.scheduled < d.frictionless
        for d in example.hindsight
    )
    assert example.scheduled_ceiling / 5 == pytest.approx(1.6045687308)
    fast = next(r for r in example.timing if r.method == "settled.fast")
    assert fast.trips == 45 and fast.gross > 0 > fast.net > fast.doubled
    assert sum(fast.daily) == pytest.approx(fast.net)
    with pytest.raises(ValidationError, match="cash flows"):
        Flow.model_validate(fast.wire() | {"fees": 0})
    bad_day = example.hindsight[0].wire() | {"frictionless": 0}
    for bad in [
        {"plans": []},
        {"timing": example.timing[:-1]},
        {"shared_ceiling": 0},
        {"hindsight": [bad_day] * 5},
        {"scheduled_ceiling": 0},
        {"hindsight": example.hindsight[:-1]},
    ]:
        with pytest.raises(ValidationError):
            Examples.model_validate(example.wire() | bad)
    with pytest.raises(ValueError, match="interrupted"):
        study_examples._settled(None)
    assert study_examples._settled(0.0) == 0.0
    draw(EXAMPLE, tmp_path)
    for f in ("morning.png", "frequency.png", "hindsight.png"):
        assert (tmp_path / f).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with pytest.raises(FileExistsError):
        draw(EXAMPLE, tmp_path)
    assert not plt.get_fignums()


def test_report_guard_never_relabels_an_operator_study(tmp_path):
    for label in ("opening", "technical", "pace"):
        (tmp_path / f"{label}.json").write_bytes(b"{}")
    with (
        patch.object(study_examples.PolicyReport, "model_validate_json") as parse,
        patch.object(study_examples.PacePanel, "model_validate_json"),
    ):
        parse.return_value.source = "historical"
        with pytest.raises(ValueError, match="pinned"):
            study_examples.main([str(tmp_path), str(tmp_path / "published.json")])
    assert not (tmp_path / "published.json").exists()


def test_publication_is_exclusive_and_rolls_back_partly_linked_outputs(tmp_path):
    original = tmp_path / "b"
    target = tmp_path / "a"
    original.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        policy_history.publish_files({target: b"a", original: b"b"})
    assert original.read_bytes() == b"keep" and not target.exists()
    with pytest.raises(ValueError):
        policy_history.publish_files({target: b"a", target / "c": b"c"})
    body = encode({"row": "demo"})
    dst = tmp_path / "desk"
    dst.mkdir(mode=0o700)
    archive = dst / (hashlib.sha256(body).hexdigest() + ".jsonl")
    archive.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        policy_history.publish(dst, [body], summary=b"{}")
    assert not archive.with_suffix(".json").exists()
    assert archive.read_bytes() == b"existing"
    assert list(dst.iterdir()) == [archive]


def test_bad_caption_cannot_leave_one_new_figure_behind(tmp_path):
    sample = Examples.model_validate_json(EXAMPLE.read_bytes())
    original = sample.timing[2]
    altered = list(sample.timing)
    altered[5] = original.model_copy(update={"method": altered[5].method})
    broken = tmp_path / "unexpected.json"
    broken.write_bytes(
        encode(sample.model_copy(update={"timing": tuple(altered)}).wire())
    )
    with pytest.raises(ValueError, match="caption"):
        draw(broken, tmp_path)
    assert not list(tmp_path.glob("*.png")) and not plt.get_fignums()


def test_daily_chart_shows_every_amount_and_has_readable_contrast():
    study = Examples.model_validate_json(EXAMPLE.read_bytes())
    fig = plt.figure(figsize=(14.25, 7.6))
    try:
        _hindsight(fig, study)
        fig.canvas.draw()
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.texts] == [
            f"{n:.2f}"
            for d in study.hindsight
            for n in (d.scheduled, d.frictionless, d.flexible)
        ]
        for cell, label in zip(
            ax.collections[0].get_facecolor(), ax.texts, strict=True
        ):
            r, g, b = [
                n / 12.92 if n <= 0.04045 else ((n + 0.055) / 1.055) ** 2.4
                for n in cell[:3]
            ]
            base = 0.05 + 0.2126 * r + 0.7152 * g + 0.0722 * b
            assert (base / 0.05 if label.get_color() == "black" else 1.05 / base) >= 4.5
        for text in [
            *fig.texts,
            *ax.texts,
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
        ]:
            rect = text.get_window_extent()
            assert fig.bbox.contains(*rect.p0) and fig.bbox.contains(*rect.p1)
    finally:
        plt.close(fig)
