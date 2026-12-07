"""Geometry helpers with explicit missing-data handling."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def joint_angle_degrees(a: Iterable[float], vertex: Iterable[float], c: Iterable[float]) -> float:
    """Return the smaller angle A-vertex-C in degrees, or NaN when undefined."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(vertex, dtype=float)
    c_arr = np.asarray(c, dtype=float)
    if a_arr.shape != (2,) or b_arr.shape != (2,) or c_arr.shape != (2,):
        return math.nan
    if not np.all(np.isfinite(np.concatenate([a_arr, b_arr, c_arr]))):
        return math.nan
    u = a_arr - b_arr
    v = c_arr - b_arr
    denominator = np.linalg.norm(u) * np.linalg.norm(v)
    if denominator <= np.finfo(float).eps:
        return math.nan
    cosine = float(np.clip(np.dot(u, v) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def euclidean_error(
    predicted_x: np.ndarray,
    predicted_y: np.ndarray,
    target_x: np.ndarray,
    target_y: np.ndarray,
) -> np.ndarray:
    """Elementwise pixel error; missing values remain NaN."""
    return np.hypot(
        np.asarray(predicted_x, dtype=float) - np.asarray(target_x, dtype=float),
        np.asarray(predicted_y, dtype=float) - np.asarray(target_y, dtype=float),
    )


def normalized_error(
    pixel_error: np.ndarray, widths: np.ndarray, heights: np.ndarray
) -> np.ndarray:
    """Normalize pixel error by frame diagonal for cross-resolution comparison."""
    diagonal = np.hypot(np.asarray(widths, dtype=float), np.asarray(heights, dtype=float))
    return np.asarray(pixel_error, dtype=float) / diagonal
