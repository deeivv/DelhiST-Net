"""Tests for graph construction."""
from __future__ import annotations

import numpy as np

from src.graph.static_graph import (
    connectivity_from_segments,
    knn_gaussian_graph,
    row_normalize,
    haversine_matrix,
)


def test_row_normalize_rows_sum_to_one():
    rng = np.random.default_rng(0)
    A = (rng.random((10, 10)) > 0.7).astype(np.float32)
    N = row_normalize(A)
    sums = N.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-5)
    assert np.allclose(np.diag(N), 0.0)


def test_knn_graph_is_symmetric_and_has_no_self_loops():
    lat = np.array([28.6, 28.61, 28.62, 28.63, 28.64])
    lon = np.array([77.2, 77.21, 77.22, 77.23, 77.24])
    A = knn_gaussian_graph(lat, lon, k=2)
    # the returned matrix is row-normalised, so the support (not the weight) is
    # what must be symmetric
    support = A > 0
    assert np.array_equal(support, support.T)
    assert np.allclose(np.diag(A), 0.0)
    assert support.sum() > 0
    assert np.allclose(A.sum(axis=1), 1.0, atol=1e-5)


def test_haversine_known_distance():
    # Delhi Gate -> India Gate is roughly 4 km
    d = haversine_matrix(np.array([28.6394, 28.6129]), np.array([77.2406, 77.2295]))
    assert 3.0e3 < d[0, 1] < 5.0e3


def test_connectivity_from_shared_endpoints():
    coords = np.array(
        [
            [[77.20, 28.60], [77.21, 28.60]],
            [[77.21, 28.60], [77.22, 28.60]],
            [[77.30, 28.70], [77.31, 28.70]],
        ]
    )
    A, deg = connectivity_from_segments(coords, tolerance_m=30.0)
    assert A[0, 1] == 1.0 and A[1, 0] == 1.0
    assert A[0, 2] == 0.0
    assert deg.tolist() == [1.0, 1.0, 0.0]
