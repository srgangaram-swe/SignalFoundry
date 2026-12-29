"""Fixed CPU learners. Each call gets completed labels and unlabeled inputs.

No dependency on an account, a broker or the future observation type at
prediction time. AlphaForge pins the optional backends in its own lockfile.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Any, Literal

import numpy as np

from signal_foundry.boundary import FoundryError
from signal_foundry.trading.rolling.contracts import CALIBRATION, ModelName
from signal_foundry.trading.rolling.grid import BPS, Array, Inputs, Sample
from signal_foundry.trading.rolling.policy import Policy, learn

Extra = Literal["xgboost", "catboost"]
OPTIONAL: tuple[Extra, ...] = ("xgboost", "catboost")
EPOCHS = 32
SEED = 42
TREES = 48


@dataclass(frozen=True)
class Training:
    data: tuple[Sample, ...]
    unseen: tuple[Inputs, ...]
    optional: tuple[Extra, ...]
    fee: int


@dataclass(frozen=True)
class Prediction:
    train_mae: float
    bps: Array


@dataclass(frozen=True)
class Models:
    forecasts: dict[ModelName, Prediction]
    neural_loss: tuple[float, float]
    policy: Policy
    constant: bool


@dataclass(frozen=True)
class Bands:
    support: Array
    resistance: Array
    vectors: int


def backends() -> tuple[tuple[str, ...], tuple[Extra, ...]]:
    available = tuple(name for name in OPTIONAL if find_spec(name) is not None)
    try:
        versions = tuple(
            f"{name} {import_module(name).__version__}"
            for name in ("numpy", "sklearn", *available)
        )
    except (ImportError, OSError) as exc:
        raise FoundryError(
            "rolling_backend", "Check the locked AlphaForge ML environment.", 503
        ) from exc
    return versions, available


def scale(x: Array, train: int) -> Array:
    """Fit the column transform to training rows only. Never use a test variance."""
    past = x[:train]
    sd = past.std(axis=0)
    return np.asarray(
        (x - past.mean(axis=0)) / np.where(sd > 1e-8, sd, 1.0), dtype=float
    )


def _matrix(job: Training, peers: bool) -> Array:
    return np.array(
        [r.features.row(peers) for r in job.data] + [x.row(peers) for x in job.unseen]
    )


def bands(job: Training) -> Bands:
    """SVR estimates the future exit relative to the last known close.

    Estimate asymmetric deviations on the 48 later calibration windows.
    This is an empirical band, with no distribution-free coverage promise.
    """
    n = len(job.data)
    end = n - CALIBRATION
    x = scale(_matrix(job, True), end)
    target = np.array([r.center for r in job.data[:end]])
    model = import_module("sklearn.svm").SVR(
        kernel="rbf", C=10.0, epsilon=1.0, gamma="scale"
    )
    model.fit(x[:end], target)
    pred = model.predict(x[end:])
    past = pred[:CALIBRATION]
    low = np.array([BPS * (r.low / r.features.reference - 1) for r in job.data[end:]])
    high = np.array([BPS * (r.high / r.features.reference - 1) for r in job.data[end:]])
    lower = min(0.0, float(np.quantile(low - past, 0.1)))
    upper = max(0.0, float(np.quantile(high - past, 0.9)))
    anchor = np.array([v.reference for v in job.unseen])
    center = pred[CALIBRATION:]
    return Bands(
        anchor * (1 + (center + lower) / BPS),
        anchor * (1 + (center + upper) / BPS),
        len(model.support_),
    )


def _regressor(name: ModelName) -> Any:
    args = dict(max_depth=4, learning_rate=0.05, random_state=SEED)
    if name == "neural":
        return import_module("sklearn.neural_network").MLPRegressor(
            hidden_layer_sizes=(16, 8, 4),
            activation="relu",
            solver="adam",
            batch_size=32,
            shuffle=False,
            random_state=SEED,
        )
    if name == "histogram":
        return import_module("sklearn.ensemble").HistGradientBoostingRegressor(
            max_iter=TREES, early_stopping=False, **args
        )
    if name == "xgboost":
        return import_module("xgboost").XGBRegressor(
            tree_method="hist", n_estimators=TREES, n_jobs=1, **args
        )
    if name == "catboost":
        return import_module("catboost").CatBoostRegressor(
            iterations=TREES,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
            **args,
        )
    raise ValueError("Unknown regression model")


def _check(pred: Array, x: Array, y: Array) -> Prediction:
    if pred.shape != (len(x),) or not np.isfinite(pred).all():
        raise FoundryError("rolling_forecast", "A forecast was invalid.", 409)
    return Prediction(float(np.abs(pred[: len(y)] - y).mean()), pred[len(y) :])


def fit(job: Training, peers: bool) -> Models:
    """Refit once per block. All methods have identical historical examples."""
    n = len(job.data)
    x = scale(_matrix(job, peers), n)
    y = np.array([r.target for r in job.data])
    constant = bool(np.ptp(y) == 0)
    first = last = 0.0
    forecasts: dict[ModelName, Prediction] = {}
    names: tuple[ModelName, ...] = ("neural", "histogram", *job.optional)
    for name in names:
        if constant:
            pred = np.full(len(x), y[0])
        elif name == "neural":
            model = _regressor(name)
            scaled_y = (y - y.mean()) / y.std()
            for epoch in range(EPOCHS):
                model.partial_fit(x[:n], scaled_y)
                if epoch == 0:
                    first = float(model.loss_)
            last = float(model.loss_)
            pred = np.asarray(model.predict(x)) * y.std() + y.mean()
        else:
            model = _regressor(name)
            model.fit(x[:n], y)
            pred = np.asarray(model.predict(x))
        forecasts[name] = _check(pred, x, y)
    return Models(forecasts, (first, last), learn(job.data, peers, job.fee), constant)
