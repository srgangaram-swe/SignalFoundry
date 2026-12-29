"""Public illustrations must use only the documented, reproducible simulation."""

from types import SimpleNamespace
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest
from pydantic import ValidationError

from foundry_build.policy_plot import BASE, DEMO, Example, export, render
from signal_foundry.trading.policy_lab.contracts import PolicyReport


def test_illustration_is_synthetic_and_cannot_overwrite(tmp_path):
    source = BASE / "policy.json"
    data = Example.model_validate_json(source.read_bytes())
    assert len(data.rows) == 15
    assert max(data.hindsight) < 10
    for row in data.rows:
        assert row.gross - row.fees == pytest.approx(sum(row.net))
    dest = tmp_path / "proof.png"
    render(source, dest)
    assert dest.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not plt.get_fignums()
    with pytest.raises(FileExistsError):
        render(source, dest)
    assert not plt.get_fignums()
    with pytest.raises(ValidationError):
        Example(rows=data.rows[:-1], hindsight=data.hindsight)
    with pytest.raises(ValidationError):
        Example(rows=data.rows, hindsight=(12.0,) * 5)


def test_export_refuses_historical_inputs_and_uses_aggregates(tmp_path):
    source = BASE / "policy.json"
    d = Example.model_validate_json(source.read_bytes())
    with patch.object(PolicyReport, "model_validate_json") as parse:
        mock = parse.return_value
        mock.source = "historical"
        destination = tmp_path / "export.json"
        with pytest.raises(ValueError, match="fixture"):
            export(source, destination)
        assert not destination.exists()
        mock.source = "fixture"
        mock.plan_digest = DEMO
        mock.backend = "xgboost"
        mock.hindsight = d.hindsight
        mock.trials = [
            SimpleNamespace(
                method=row.method,
                totals=SimpleNamespace(gross=row.gross, costs=row.fees, daily=row.net),
            )
            for row in d.rows
        ]
        export(source, destination)
        assert source.read_bytes() == destination.read_bytes()
