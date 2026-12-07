"""Presentation-ready plots generated only from measured or labeled data."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hoopvision-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "hoopvision-xdg-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_angle_timeseries(raw: pd.DataFrame, smoothed: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    time = raw["timestamp_s"]
    for axis, column, label in zip(
        axes,
        ("elbow_angle_deg", "knee_angle_deg"),
        ("Elbow angle", "Knee angle"),
        strict=True,
    ):
        axis.plot(time, raw[column], color="#999999", linewidth=1, label="Raw")
        axis.plot(
            smoothed["timestamp_s"],
            smoothed[column],
            color="#0057B8",
            linewidth=2,
            label="Smoothed",
        )
        axis.set_ylabel("Degrees")
        axis.set_title(label)
        axis.grid(alpha=0.25)
        axis.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_ball_trajectory(raw: pd.DataFrame, smoothed: pd.DataFrame, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    raw_mask = raw["ball_observed"].fillna(False).astype(bool)
    axis.scatter(
        raw.loc[raw_mask, "ball_x"], raw.loc[raw_mask, "ball_y"], s=18, alpha=0.65, label="Observed"
    )
    smooth_mask = np.isfinite(smoothed["ball_x"]) & np.isfinite(smoothed["ball_y"])
    axis.plot(
        smoothed.loc[smooth_mask, "ball_x"],
        smoothed.loc[smooth_mask, "ball_y"],
        color="#FFCB05",
        linewidth=2,
        label="Smoothed",
    )
    axis.invert_yaxis()
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("Image x (pixels)")
    axis.set_ylabel("Image y (pixels; downward in source image)")
    axis.set_title("Projected basketball trajectory")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
