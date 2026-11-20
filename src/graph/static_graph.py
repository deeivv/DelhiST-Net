"""Static (physical) graph construction.

The static prior is a Gaussian-kernel k-nearest-neighbour graph on node
coordinates, optionally combined with road-topology connectivity. Weights are
row-normalized so that a graph convolution is a convex combination of
neighbour states (no degree explosion).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distance in metres."""
    lat = np.deg2rad(np.asarray(lat, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon, dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2.0) ** 2
    return 6371000.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def knn_gaussian_graph(
    lat: np.ndarray,
    lon: np.ndarray,
    k: int = 8,
    sigma_quantile: float = 0.5,
    symmetrize: bool = True,
) -> np.ndarray:
    """Gaussian-kernel kNN adjacency (self-loops excluded)."""
    dist = haversine_matrix(lat, lon)
    np.fill_diagonal(dist, np.inf)
    n = dist.shape[0]
    k = int(min(k, n - 1))
    idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
    d_knn = np.take_along_axis(dist, idx, axis=1)
    sigma = float(np.quantile(d_knn, sigma_quantile))
    sigma = max(sigma, 1.0)

    A = np.zeros((n, n), dtype=np.float32)
    rows = np.repeat(np.arange(n), k)
    A[rows, idx.ravel()] = np.exp(-(d_knn.ravel() ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    if symmetrize:
        A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return row_normalize(A)


def row_normalize(A: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    A = np.asarray(A, dtype=np.float32).copy()
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1, keepdims=True)
    isolated = deg.ravel() <= eps
    A = A / np.maximum(deg, eps)
    if isolated.any():  # self-loop for isolated nodes keeps messages well defined
        A[isolated, isolated] = 1.0
    return A.astype(np.float32)


def combine_topology(
    distance_graph: np.ndarray,
    connectivity: np.ndarray,
    weight_topo: float = 1.0,
) -> np.ndarray:
    """Fuse the geometric kNN graph with road connectivity, then normalize."""
    topo = (connectivity > 0).astype(np.float32)
    fused = np.maximum(distance_graph, weight_topo * topo)
    return row_normalize(fused)


def connectivity_from_segments(
    seg_coords: np.ndarray,
    tolerance_m: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build road-topology adjacency from segment endpoint polylines.

    ``seg_coords`` is ``[N, P, 2]`` with ``(lon, lat)`` vertices. Two segments are
    connected when any of their endpoints coincide within ``tolerance_m``.
    Returns ``(adjacency, endpoint_degree)``.
    """
    seg_coords = np.asarray(seg_coords, dtype=np.float64)
    n = seg_coords.shape[0]
    ends = np.concatenate([seg_coords[:, 0, :], seg_coords[:, -1, :]], axis=0)  # [2N, 2]
    lat = ends[:, 1]
    lon = ends[:, 0]
    dist = haversine_matrix(lat, lon)
    close = dist < tolerance_m
    node_of_end = np.concatenate([np.arange(n), np.arange(n)])
    A = np.zeros((n, n), dtype=np.float32)
    ii, jj = np.where(close)
    src, dst = node_of_end[ii], node_of_end[jj]
    A[src, dst] = 1.0
    np.fill_diagonal(A, 0.0)
    degree = A.sum(axis=1)
    return A, degree
