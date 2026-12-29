"""Tree comparisons. The caller separates settled examples from pending inputs."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

import numpy as np

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.policy_lab.contracts import CORE, NEWS, Mode
from signal_foundry.trading.policy_lab.panel import Array
from signal_foundry.trading.policy_lab.plan import Backend

BAGS = 4
TREES = 48


@dataclass(frozen=True)
class Forecasts:
    test: dict[Mode, Array]
    residuals: dict[Mode, float]


@dataclass(frozen=True)
class Scaling:
    low: Array
    high: Array
    median: Array
    width: Array

    def apply(self, a: Array) -> Array:
        return (np.clip(a, self.low, self.high) - self.median) / self.width


def robust(x: Array) -> Scaling:
    """Winsorize and scale from the actual training draw, including repeated days."""
    low, q1, center, q3, high = np.quantile(x, [0.01, 0.25, 0.5, 0.75, 0.99], axis=0)
    return Scaling(low, high, center, np.where(q3 - q1 > 1e-8, q3 - q1, 1.0))


def _regressor(backend: Backend, seed: int, forest: bool) -> Any:
    try:
        if forest:
            return import_module("sklearn.ensemble").RandomForestRegressor(
                n_estimators=TREES,
                bootstrap=True,
                min_samples_leaf=12,
                max_depth=5,
                max_features=0.75,
                n_jobs=1,
                random_state=seed,
            )
        if backend == "xgboost":
            return import_module("xgboost").XGBRegressor(
                n_estimators=TREES,
                objective="reg:squarederror",
                tree_method="hist",
                n_jobs=1,
                reg_lambda=10,
                min_child_weight=16,
                max_depth=2,
                learning_rate=0.05,
                random_state=seed,
            )
        return import_module("sklearn.ensemble").HistGradientBoostingRegressor(
            max_iter=TREES,
            early_stopping=False,
            l2_regularization=10,
            min_samples_leaf=16,
            max_depth=2,
            learning_rate=0.05,
            random_state=seed,
        )
    except (ImportError, OSError) as exc:
        raise FoundryError(
            "policy_backend",
            "Install the requested backend from the locked worker extras.",
            503,
        ) from exc


def _predict(
    backend: Backend,
    x: Array,
    y: Array,
    test: Array,
    *,
    clean: bool,
    forest: bool,
    seed: int,
) -> Array:
    if clean:
        transform = robust(x)
        x = transform.apply(x)
        test = transform.apply(test)
        a, b = np.quantile(y, [0.01, 0.99])
        y = np.clip(y, a, b)
    if np.ptp(y) == 0:
        return np.full(len(test), float(y[0]))
    model = _regressor(backend, seed, forest)
    model.fit(x, y)
    result = np.asarray(model.predict(test), dtype=float)
    if result.shape != (len(test),) or not np.isfinite(result).all():
        raise ValueError("Invalid tree prediction")
    return result


def day_draw(days: Array, seed: int) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Resample whole trading dates. Never detach a stock from its cohort."""
    rng = np.random.default_rng(seed)
    labels = np.unique(days)
    return np.concatenate(
        [np.flatnonzero(days == i) for i in rng.choice(labels, len(labels))]
    )


def bagged[K](
    backend: Backend, matrices: dict[K, Array], y: Array, days: Array, seed: int
) -> dict[K, Array]:
    """Fit each view on the same four draws of earlier dates.

    Training rows come first. Predict the complete matrix once per draw to
    keep training residuals and unobserved test outcomes strictly separate.
    """
    fitted: dict[K, Array] = {}
    if len(y) < 32 or len(days) != len(y) or not np.isfinite(y).all():
        raise ValueError("Invalid resampling labels")
    sub_seeds = np.random.SeedSequence(seed).generate_state(BAGS)
    draws = [(day_draw(days, int(s)), int(s)) for s in sub_seeds]
    for name, features in matrices.items():
        if len(features) < len(y) or not np.isfinite(features).all():
            raise ValueError("Invalid resampling features")
        bag = np.zeros(len(features))
        for sample, child in draws:
            bag += _predict(
                backend,
                features[sample],
                y[sample],
                features,
                clean=True,
                forest=False,
                seed=child,
            )
        fitted[name] = bag / BAGS
    return fitted


def predict(
    backend: Backend,
    x: Array,
    y: Array,
    days: Array,
    test: Array,
    news: tuple[Array, Array] | None,
    seed: int,
) -> Forecasts:
    """For each booster bag, change only the event columns across ablations."""
    if not (
        len(x) == len(y) == len(days)
        and len(y) >= 32
        and len(test) > 0
        and np.isfinite(y).all()
    ):
        raise ValueError("Insufficient settled examples")
    full = np.vstack([x, test])
    if not np.isfinite(full).all():
        raise ValueError("Incomplete forecast input")
    fitted: dict[Mode, Array] = {}
    for k in CORE[:3]:
        fitted[k] = _predict(
            backend, x, y, full, clean=k != "boost", forest=k == "forest", seed=seed
        )
    matrices: dict[Mode, Array] = {"bag": full}
    if news is not None:
        aux = np.vstack(news)
        if aux.shape != (len(full), 3) or not np.isfinite(aux).all():
            raise ValueError("Incomplete event signal")
        matrices[NEWS[0]] = np.column_stack([full, aux[:, :2]])
        matrices[NEWS[1]] = np.column_stack([full, aux])
    fitted.update(bagged(backend, matrices, y, days, seed))
    return Forecasts(
        {k: v[len(x) :] for k, v in fitted.items()},
        {k: float(np.abs(v[: len(x)] - y).sum()) for k, v in fitted.items()},
    )
