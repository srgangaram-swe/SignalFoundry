"""Predeclared 30-minute study. Keep forecasts separate from exit policies."""

from __future__ import annotations

from collections.abc import Iterable
from importlib import import_module
from typing import Literal

import numpy as np

from signal_foundry.trading.rolling.contracts import (
    EXTENDED,
    HORIZON,
    DecisionRule,
    EnsemblePoint,
    EnsembleRefit,
    FeatureSet,
    ThirtyMinutes,
)
from signal_foundry.trading.rolling.grid import Array, Fold, Inputs, Sample
from signal_foundry.trading.rolling.learners import SEED, TREES, scale
from signal_foundry.trading.rolling.ledger import Account, Market, account

Exit = Literal["recheck", "band"]


def _forecast(
    train: tuple[Sample, ...], unseen: tuple[Inputs, ...], peers: bool
) -> tuple[Array, float]:
    """Same rows and weights for both feature sets. Test inputs have no labels."""
    linear = import_module("sklearn.linear_model")
    trees = import_module("sklearn.ensemble")
    n = len(train)
    raw = np.array(
        [r.features.row(peers) for r in train] + [x.row(peers) for x in unseen]
    )
    x = scale(raw, n)
    y = np.array([r.target for r in train])
    models = (
        linear.Ridge(alpha=10.0, solver="svd"),
        trees.RandomForestRegressor(
            n_estimators=TREES, max_depth=4, n_jobs=1, random_state=SEED
        ),
        trees.HistGradientBoostingRegressor(
            max_iter=TREES,
            max_depth=4,
            learning_rate=0.05,
            early_stopping=False,
            random_state=SEED,
        ),
    )
    predictions = np.column_stack([model.fit(x[:n], y).predict(x) for model in models])
    if not np.isfinite(predictions).all():
        raise ValueError("Invalid ensemble forecast")
    return predictions[n:], float(np.abs(predictions[:n].mean(axis=1) - y).mean())


def _append(fold: Fold, points: list[EnsemblePoint], m: Market) -> EnsembleRefit:
    xs = tuple(r.features for r in fold.test)
    own, a = _forecast(fold.training, xs, False)
    augmented, b = _forecast(fold.training, xs, True)
    record = EnsembleRefit(
        first=len(points),
        at=xs[0].at,
        count=len(xs),
        training_points=len(fold.training),
        trained_through=fold.training[-1].exit_at,
        own_training_mae=a,
        peer_training_mae=b,
    )
    for i, row in enumerate(fold.test):
        points.append(
            EnsemblePoint(
                opened=m.positions[xs[i].at],
                actual_bps=row.target,
                own=own[i].tolist(),
                peers=augmented[i].tolist(),
            )
        )
    return record


def evaluate(
    m: Market, features: FeatureSet, rule: Exit, points: list[EnsemblePoint]
) -> DecisionRule:
    """Hold for at most six steps. After the final forecast only exits are allowed.

    Close at the first nonqualifying update or age 30. An expiry cannot
    simultaneously start another trade. No point spans an overnight gap.
    """
    ledger = Account(account(m))
    latest = {p.opened: p for p in points}
    for first, stop in zip(sorted(m.starts), sorted(m.ends), strict=True):
        for start in range(first, stop, HORIZON):
            entry = ledger.book.entry
            held = entry is not None
            desired = held
            if (p := latest.get(start)) is not None:
                values = p.own if features == "own" else p.peers
                limit = 0.0 if held and rule == "band" else m.tape.hurdle_bps
                desired = sum(values) / len(values) > limit
                ledger.book.decisions += 1
            if entry and start - m.positions[entry[0]] >= EXTENDED:
                desired = False
            ledger.step(m, start, desired)
    return DecisionRule(features=features, exit_rule=rule, path=ledger.path(m))


def extended(batches: Iterable[Fold], m: Market) -> ThirtyMinutes:
    points: list[EnsemblePoint] = []
    blocks = tuple(_append(batch, points, m) for batch in batches)
    inputs: tuple[FeatureSet, ...] = ("own", "peers")
    exits: tuple[Exit, ...] = ("recheck", "band")
    policies = tuple(evaluate(m, f, r, points) for f in inputs for r in exits)
    return ThirtyMinutes(blocks=blocks, points=tuple(points), policies=policies)
