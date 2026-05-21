"""Prototype model layer.

The pipeline is built so a researcher can drop in a quick model and get a
signal fast. We use a small Keras model when TensorFlow is available, and
fall back to a dependency-free logistic-regression-style baseline otherwise,
so the pipeline still runs in minimal environments (e.g. CI smoke tests).
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

try:  # TensorFlow is the primary backend (see requirements.txt)
    import tensorflow as tf  # type: ignore
    _HAS_TF = True
except Exception:  # pragma: no cover - exercised only in minimal envs
    _HAS_TF = False


def _input_consistency_check(X: list[list[float]], y: list[int]) -> None:
    """Guard against model-input defects before training begins."""
    if not X:
        raise ValueError("empty feature matrix")
    if len(X) != len(y):
        raise ValueError(f"X/y length mismatch: {len(X)} vs {len(y)}")
    width = len(X[0])
    for i, row in enumerate(X):
        if len(row) != width:
            raise ValueError(f"row {i} has width {len(row)}, expected {width}")
        if any(not isinstance(v, (int, float)) for v in row):
            raise ValueError(f"row {i} contains non-numeric values")


def train(X: list[list[float]], y: list[int], epochs: int = 5):
    """Train a prototype classifier and return (model, metrics)."""
    _input_consistency_check(X, y)
    n_features = len(X[0])

    if _HAS_TF:
        logger.info("Training Keras model on %d samples, %d features",
                    len(X), n_features)
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(n_features,)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(optimizer="adam", loss="binary_crossentropy",
                      metrics=["accuracy"])
        import numpy as np
        history = model.fit(np.array(X), np.array(y), epochs=epochs, verbose=0)
        acc = float(history.history["accuracy"][-1])
        return model, {"backend": "tensorflow", "train_accuracy": round(acc, 4)}

    # ----- dependency-free fallback (gradient descent on logistic loss) -----
    logger.warning("TensorFlow not installed; using built-in baseline model")
    import math

    weights = [0.0] * n_features
    bias = 0.0
    lr = 0.1
    for _ in range(epochs * 50):
        for row, target in zip(X, y):
            z = bias + sum(w * x for w, x in zip(weights, row))
            pred = 1 / (1 + math.exp(-z))
            err = pred - target
            bias -= lr * err
            for j in range(n_features):
                weights[j] -= lr * err * row[j]

    correct = 0
    for row, target in zip(X, y):
        z = bias + sum(w * x for w, x in zip(weights, row))
        correct += int((1 / (1 + math.exp(-z)) >= 0.5) == bool(target))
    acc = correct / len(y)
    model = {"weights": weights, "bias": bias}
    return model, {"backend": "baseline", "train_accuracy": round(acc, 4)}
