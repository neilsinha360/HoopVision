"""End-to-end inference, smoothing, fitting, plotting, and rendering."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .models import UltralyticsPredictor
from .plots import plot_angle_timeseries, plot_ball_trajectory
from .render import render_video
from .smoothing import smooth_predictions
from .trajectory import fit_quadratic, fit_time_trajectory


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def video_metadata(path: Path) -> dict[str, float | int | str]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")
    metadata = {
        "video": str(path.resolve()),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)) or 30.0,
        "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    capture.release()
    return metadata


def infer_video(
    video: Path,
    predictor: UltralyticsPredictor,
    shot_start: int = 0,
    shot_end: int | None = None,
) -> pd.DataFrame:
    metadata = video_metadata(video)
    capture = cv2.VideoCapture(str(video))
    rows: list[dict[str, float | int | bool | str]] = []
    frame_index = 0
    end = int(metadata["frame_count"]) - 1 if shot_end is None else shot_end
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index > end:
            break
        if frame_index >= shot_start:
            row = predictor.frame(frame)
            row.update(
                {
                    "video_id": video.stem,
                    "frame_idx": frame_index,
                    "timestamp_s": frame_index / float(metadata["fps"]),
                    "width": int(metadata["width"]),
                    "height": int(metadata["height"]),
                }
            )
            rows.append(row)
        frame_index += 1
    capture.release()
    if not rows:
        raise ValueError("No frames were processed; check shot_start and shot_end")
    return pd.DataFrame(rows)


def run_analysis(
    video: Path,
    output_root: Path,
    shooting_side: str = "right",
    release_frame: int | None = None,
    shot_start: int = 0,
    shot_end: int | None = None,
    smoothing_window: int = 5,
    pose_weights: str = "yolo11n-pose.pt",
    detector_weights: str = "yolo11n.pt",
    device: str = "auto",
    image_size: int = 960,
    pose_confidence: float = 0.25,
    ball_confidence: float = 0.10,
    fit_method: str = "ransac",
) -> Path:
    """Analyze one video and return its output directory."""
    video = Path(video)
    output_dir = Path(output_root) / video.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_device = choose_device(device)
    predictor = UltralyticsPredictor(
        pose_weights=pose_weights,
        detector_weights=detector_weights,
        device=selected_device,
        image_size=image_size,
        pose_confidence=pose_confidence,
        ball_confidence=ball_confidence,
        shooting_side=shooting_side,
    )
    raw = infer_video(video, predictor, shot_start=shot_start, shot_end=shot_end)
    smoothed = smooth_predictions(raw, smoothing_window, pose_confidence)
    raw.to_csv(output_dir / "predictions_raw.csv", index=False)
    smoothed.to_csv(output_dir / f"predictions_smooth_w{smoothing_window}.csv", index=False)

    trajectory = None
    trajectory_info: dict[str, object] = {"fit_success": False}
    airborne = smoothed.copy()
    if release_frame is not None:
        airborne = airborne[airborne["frame_idx"] >= release_frame]
    valid_ball = np.isfinite(airborne["ball_x"]) & np.isfinite(airborne["ball_y"])
    if valid_ball.sum() >= 3:
        try:
            trajectory = fit_quadratic(
                airborne.loc[valid_ball, "ball_x"].to_numpy(),
                airborne.loc[valid_ball, "ball_y"].to_numpy(),
                frame_height=float(raw["height"].iloc[0]),
                method=fit_method,
            )
            trajectory_info = {"fit_success": True, **trajectory.as_dict()}
            trajectory_info["time_parameterization"] = fit_time_trajectory(
                airborne.loc[valid_ball, "timestamp_s"].to_numpy(),
                airborne.loc[valid_ball, "ball_x"].to_numpy(),
                airborne.loc[valid_ball, "ball_y"].to_numpy(),
            )
            if release_frame is not None:
                release_row = smoothed[smoothed["frame_idx"] == release_frame]
                if not release_row.empty and np.isfinite(release_row["ball_x"].iloc[0]):
                    trajectory_info["release_frame"] = release_frame
                    trajectory_info["projected_release_angle_deg"] = (
                        trajectory.projected_angle_degrees(float(release_row["ball_x"].iloc[0]))
                    )
        except ValueError as error:
            trajectory_info["failure_reason"] = str(error)
    else:
        trajectory_info["failure_reason"] = "Fewer than three valid airborne ball positions"

    metadata = video_metadata(video)
    metadata.update(
        {
            "shooting_side": shooting_side,
            "release_frame": release_frame,
            "shot_start": shot_start,
            "shot_end": shot_end,
            "smoothing_window": smoothing_window,
            "pose_weights": pose_weights,
            "detector_weights": detector_weights,
            "device": selected_device,
            "image_size": image_size,
            "pose_confidence": pose_confidence,
            "ball_confidence": ball_confidence,
            "coordinate_convention": "origin top-left; x rightward; image y downward",
            "release_angle_interpretation": "projected image-plane angle, not calibrated 3D",
        }
    )
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output_dir / "trajectory.json").write_text(
        json.dumps(trajectory_info, indent=2), encoding="utf-8"
    )
    plot_angle_timeseries(raw, smoothed, output_dir / "joint_angles.png")
    plot_ball_trajectory(raw, smoothed, output_dir / "ball_trajectory.png")
    render_video(
        video,
        smoothed,
        output_dir / "annotated.mp4",
        trajectory,
        trajectory_start_frame=release_frame,
    )
    return output_dir
