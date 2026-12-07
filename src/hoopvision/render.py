"""Render measured pose, ball tracking, and fitted projected arc onto video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .trajectory import QuadraticTrajectory

SKELETON = (
    ("shoulder", "elbow"),
    ("elbow", "wrist"),
    ("shoulder", "hip"),
    ("hip", "knee"),
    ("knee", "ankle"),
)


def _point(row: pd.Series, joint: str) -> tuple[int, int] | None:
    x, y = row.get(f"{joint}_x"), row.get(f"{joint}_y")
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    return round(x), round(y)


def render_video(
    input_video: Path,
    predictions: pd.DataFrame,
    output_video: Path,
    trajectory: QuadraticTrajectory | None = None,
    trajectory_start_frame: int | None = None,
) -> None:
    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {input_video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise ValueError(f"Could not create video: {output_video}")

    rows = predictions.set_index("frame_idx")
    trail: list[tuple[int, int]] = []
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index in rows.index:
            row = rows.loc[frame_index]
            for first, second in SKELETON:
                a, b = _point(row, first), _point(row, second)
                if a is not None and b is not None:
                    cv2.line(frame, a, b, (0, 210, 255), 3, cv2.LINE_AA)
            for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
                point = _point(row, joint)
                if point is not None:
                    cv2.circle(frame, point, 5, (255, 80, 0), -1, cv2.LINE_AA)
            elbow = row.get("elbow_angle_deg", np.nan)
            knee = row.get("knee_angle_deg", np.nan)
            label_x = max(25, width - 330)
            cv2.rectangle(frame, (label_x - 10, 10), (width - 15, 88), (15, 15, 15), -1)
            cv2.putText(
                frame,
                f"Elbow: {elbow:.1f} deg" if np.isfinite(elbow) else "Elbow: missing",
                (label_x, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Knee: {knee:.1f} deg" if np.isfinite(knee) else "Knee: missing",
                (label_x, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            ball = _point(row, "ball")
            if ball is not None:
                interpolated = bool(row.get("ball_interpolated", False))
                color = (0, 165, 255) if interpolated else (0, 255, 0)
                cv2.circle(frame, ball, 10, color, 3, cv2.LINE_AA)
                trail.append(ball)
            for start, end in zip(trail[-45:-1], trail[-44:], strict=False):
                cv2.line(frame, start, end, (0, 200, 255), 2, cv2.LINE_AA)
        if trajectory is not None and (
            trajectory_start_frame is None or frame_index >= trajectory_start_frame
        ):
            x_start = 0.0 if trajectory.x_min is None else trajectory.x_min
            x_end = float(width - 1) if trajectory.x_max is None else trajectory.x_max
            margin = 0.04 * max(x_end - x_start, 1.0)
            x_values = np.linspace(max(0.0, x_start - margin), min(width - 1, x_end + margin), 300)
            y_values = trajectory.predict_image_y(x_values)
            valid = (y_values >= 0) & (y_values < height)
            points = np.column_stack([x_values[valid], y_values[valid]]).astype(np.int32)
            if len(points) >= 2:
                cv2.polylines(frame, [points], False, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            "Projected image-plane measurements",
            (25, height - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        frame_index += 1
    capture.release()
    writer.release()
