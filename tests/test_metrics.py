"""Metric unit tests (hand-computed values)."""
from __future__ import annotations

import numpy as np

from src.evaluation.metrics import masked_classification, masked_regression


def test_regression_known_values():
    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    p = np.array([[2.0, 2.0], [3.0, 6.0]])
    m = np.ones_like(y)
    out = masked_regression(y, p, m, min_speed=0.0)
    assert abs(out["mae"] - 0.75) < 1e-9
    assert abs(out["rmse"] - np.sqrt(1.25)) < 1e-9
    assert out["n"] == 4


def test_regression_ignores_masked_cells():
    y = np.array([[1.0, 100.0]])
    p = np.array([[1.0, 0.0]])
    m = np.array([[1.0, 0.0]])
    out = masked_regression(y, p, m, min_speed=0.0)
    assert out["mae"] == 0.0


def test_classification_perfect_prediction():
    y = np.array([[0, 1, 2, 1]])
    out = masked_classification(y, y.copy(), 3)
    assert out["accuracy"] == 1.0
    assert out["macro_f1"] == 1.0
    assert out["confusion_matrix"] == [[1, 0, 0], [0, 2, 0], [0, 0, 1]]


def test_classification_ignores_negative_labels():
    y = np.array([[0, -1, 2]])
    pred = np.array([[0, 1, 2]])
    out = masked_classification(y, pred, 3)
    assert out["n"] == 2
    assert out["accuracy"] == 1.0
