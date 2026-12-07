"""Centered, missing-aware temporal smoothing used by the ablation study."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .geometry import joint_angle_degrees

JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


def validate_window(window: int) -> None:
    if window < 1 or window % 2 == 0:
        raise ValueError("Smoothing window must be a positive odd integer")


def centered_nanmean(values: np.ndarray, window: int, min_observations: int = 1) -> np.ndarray:
    """Centered moving mean that ignores NaNs and never wraps sequence boundaries."""
    validate_window(window)
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("centered_nanmean expects a one-dimensional sequence")
    if window == 1:
        return values.copy()
    half = window // 2
    result = np.full(values.shape, np.nan, dtype=float)
    for index in range(len(values)):
        chunk = values[max(0, index - half) : min(len(values), index + half + 1)]
        valid = chunk[np.isfinite(chunk)]
        if len(valid) >= min_observations:
            result[index] = float(np.mean(valid))
    return result


def smooth_predictions(
    raw: pd.DataFrame,
    window: int,
    keypoint_confidence: float = 0.25,
    min_observations: int = 1,
) -> pd.DataFrame:
    """Smooth pose and ball coordinates while retaining provenance flags.

    The returned table has the same schema as the raw table. Raw data should always be
    saved separately. A coordinate synthesized from neighboring observations is marked by
    ``<item>_interpolated=True`` and is never presented as an observed detection.
    """
    validate_window(window)
    result = raw.copy()

    for joint in JOINTS:
        x_col, y_col, conf_col = f"{joint}_x", f"{joint}_y", f"{joint}_conf"
        if not {x_col, y_col}.issubset(result.columns):
            continue
        observed = np.isfinite(result[x_col]) & np.isfinite(result[y_col])
        if conf_col in result:
            observed &= result[conf_col].fillna(0).to_numpy() >= keypoint_confidence
        for column in (x_col, y_col):
            values = result[column].where(observed).to_numpy(dtype=float)
            result[column] = centered_nanmean(values, window, min_observations)
        smoothed_valid = np.isfinite(result[x_col]) & np.isfinite(result[y_col])
        result[f"{joint}_observed"] = observed
        result[f"{joint}_interpolated"] = smoothed_valid & ~observed

    if {"ball_x", "ball_y"}.issubset(result.columns):
        observed = (
            result.get("ball_observed", pd.Series(False, index=result.index))
            .fillna(False)
            .astype(bool)
            & np.isfinite(result["ball_x"])
            & np.isfinite(result["ball_y"])
        )
        for column in ("ball_x", "ball_y"):
            values = result[column].where(observed).to_numpy(dtype=float)
            result[column] = centered_nanmean(values, window, min_observations)
        smoothed_valid = np.isfinite(result["ball_x"]) & np.isfinite(result["ball_y"])
        result["ball_observed"] = observed
        result["ball_interpolated"] = smoothed_valid & ~observed

    if all(f"{joint}_x" in result for joint in JOINTS):
        result["elbow_angle_deg"] = [
            joint_angle_degrees(
                (row.shoulder_x, row.shoulder_y),
                (row.elbow_x, row.elbow_y),
                (row.wrist_x, row.wrist_y),
            )
            for row in result.itertuples()
        ]
        result["knee_angle_deg"] = [
            joint_angle_degrees(
                (row.hip_x, row.hip_y),
                (row.knee_x, row.knee_y),
                (row.ankle_x, row.ankle_y),
            )
            for row in result.itertuples()
        ]
    result["smoothing_window"] = window
    return result
