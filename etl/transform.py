"""Transformation layer: turn validated raw records into a numeric feature
matrix suitable for model training.

Steps performed:
  * one-hot encode the categorical ``category`` field
  * standard-scale the numeric features (zero mean, unit variance)
  * assemble an (X, y) pair plus the fitted parameters so the same
    transformation can be replayed deterministically (reproducibility).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

NUMERIC_FEATURES = ["feature_a", "feature_b"]


@dataclass
class FittedTransform:
    categories: list[str]
    means: dict[str, float]
    stds: dict[str, float]

    def feature_names(self) -> list[str]:
        return NUMERIC_FEATURES + [f"category={c}" for c in self.categories]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float], mean: float) -> float:
    if len(values) < 2:
        return 1.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return var ** 0.5 or 1.0


def fit(records: list[dict]) -> FittedTransform:
    """Learn scaling parameters and category vocabulary from clean records."""
    categories = sorted({r["category"] for r in records})
    means, stds = {}, {}
    for feat in NUMERIC_FEATURES:
        col = [float(r[feat]) for r in records]
        m = _mean(col)
        means[feat] = m
        stds[feat] = _std(col, m)
    logger.info("Fitted transform: %d categories, features=%s",
                len(categories), NUMERIC_FEATURES)
    return FittedTransform(categories=categories, means=means, stds=stds)


def apply(records: list[dict], transform: FittedTransform):
    """Apply a fitted transform, returning (X, y) as nested lists."""
    X: list[list[float]] = []
    y: list[int] = []
    for r in records:
        row = [
            (float(r[feat]) - transform.means[feat]) / transform.stds[feat]
            for feat in NUMERIC_FEATURES
        ]
        row += [1.0 if r["category"] == c else 0.0 for c in transform.categories]
        X.append(row)
        y.append(int(r["label"]))
    return X, y


def fit_transform(records: list[dict]):
    transform = fit(records)
    X, y = apply(records, transform)
    return X, y, transform
