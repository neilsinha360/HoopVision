"""Synthetic smoke-test data. These outputs are never experimental findings."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .geometry import joint_angle_degrees
from .render import render_video
from .smoothing import JOINTS, smooth_predictions
from .trajectory import fit_quadratic


def _pose(frame: int, frames: int) -> dict[str, tuple[float, float]]:
    phase = frame / max(frames - 1, 1)
    hip = np.array([310.0, 420.0 - 12.0 * np.sin(np.pi * phase)])
    shoulder = hip + np.array([0.0, -145.0])
    knee_flex = 55.0 - 35.0 * np.sin(np.pi * phase)
    knee = hip + np.array([25.0 + knee_flex * 0.25, 105.0])
    ankle = knee + np.array([-15.0, 125.0])
    arm_phase = np.clip((frame - 35) / 65, 0, 1)
    elbow = shoulder + np.array([55.0 + 30.0 * arm_phase, 55.0 - 75.0 * arm_phase])
    wrist = elbow + np.array([45.0 + 50.0 * arm_phase, 45.0 - 80.0 * arm_phase])
    return {
        "shoulder": tuple(shoulder),
        "elbow": tuple(elbow),
        "wrist": tuple(wrist),
        "hip": tuple(hip),
        "knee": tuple(knee),
        "ankle": tuple(ankle),
    }


def generate_synthetic_dataset(
    output_dir: Path,
    frames: int = 180,
    fps: float = 60.0,
    width: int = 960,
    height: int = 720,
    seed: int = 442,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "synthetic_shot.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise ValueError("Could not create synthetic video")
    rng = np.random.default_rng(seed)
    gt_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []
    release, flight_end = 70, 150

    for frame_index in range(frames):
        frame = np.full((height, width, 3), (28, 35, 42), dtype=np.uint8)
        cv2.line(frame, (0, 615), (width, 615), (100, 120, 100), 3)
        cv2.rectangle(frame, (790, 180), (800, 390), (220, 220, 220), 5)
        cv2.ellipse(frame, (735, 310), (65, 14), 0, 0, 360, (220, 220, 220), 4)
        points = _pose(frame_index, frames)
        for first, second in (
            ("shoulder", "elbow"),
            ("elbow", "wrist"),
            ("shoulder", "hip"),
            ("hip", "knee"),
            ("knee", "ankle"),
        ):
            cv2.line(
                frame,
                tuple(map(int, points[first])),
                tuple(map(int, points[second])),
                (80, 190, 255),
                5,
                cv2.LINE_AA,
            )
        for point in points.values():
            cv2.circle(frame, tuple(map(int, point)), 7, (255, 150, 40), -1, cv2.LINE_AA)

        ball: tuple[float, float] | None = None
        if frame_index < release:
            ball = (points["wrist"][0] + 12, points["wrist"][1] - 8)
        elif frame_index <= flight_end:
            u = (frame_index - release) / (flight_end - release)
            ball = (points["wrist"][0] + 12 + 360 * u, 215 - 180 * u + 225 * u * u)
        if ball is not None:
            cv2.circle(frame, tuple(map(int, ball)), 13, (0, 125, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(map(int, ball)), 13, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            "SYNTHETIC SMOKE TEST - NOT EXPERIMENTAL DATA",
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (100, 210, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

        base: dict[str, object] = {
            "video_id": "synthetic_shot",
            "frame_idx": frame_index,
            "timestamp_s": frame_index / fps,
            "width": width,
            "height": height,
        }
        gt = dict(base)
        pred = dict(base)
        for joint in JOINTS:
            x, y = points[joint]
            gt.update({f"{joint}_x": x, f"{joint}_y": y, f"{joint}_status": "visible"})
            missing = rng.random() < 0.035
            pred.update(
                {
                    f"{joint}_x": np.nan if missing else x + rng.normal(0, 4.0),
                    f"{joint}_y": np.nan if missing else y + rng.normal(0, 4.0),
                    f"{joint}_conf": 0.0 if missing else float(rng.uniform(0.75, 0.99)),
                }
            )
        gt["elbow_angle_deg"] = joint_angle_degrees(
            points["shoulder"], points["elbow"], points["wrist"]
        )
        gt["knee_angle_deg"] = joint_angle_degrees(points["hip"], points["knee"], points["ankle"])
        pred["elbow_angle_deg"] = joint_angle_degrees(
            (pred["shoulder_x"], pred["shoulder_y"]),
            (pred["elbow_x"], pred["elbow_y"]),
            (pred["wrist_x"], pred["wrist_y"]),
        )
        pred["knee_angle_deg"] = joint_angle_degrees(
            (pred["hip_x"], pred["hip_y"]),
            (pred["knee_x"], pred["knee_y"]),
            (pred["ankle_x"], pred["ankle_y"]),
        )
        if ball is None:
            gt.update(
                {
                    "ball_x": np.nan,
                    "ball_y": np.nan,
                    "ball_status": "missing",
                    "ball_phase": "missing",
                }
            )
            pred.update(
                {"ball_x": np.nan, "ball_y": np.nan, "ball_conf": np.nan, "ball_observed": False}
            )
        else:
            gt.update(
                {
                    "ball_x": ball[0],
                    "ball_y": ball[1],
                    "ball_status": "visible",
                    "ball_phase": "airborne" if frame_index >= release else "held",
                }
            )
            missed = rng.random() < 0.10
            outlier = rng.random() < 0.025
            noise = rng.normal(0, 6.0, size=2) + (rng.normal(0, 45, size=2) if outlier else 0)
            pred.update(
                {
                    "ball_x": np.nan if missed else ball[0] + noise[0],
                    "ball_y": np.nan if missed else ball[1] + noise[1],
                    "ball_conf": np.nan if missed else float(rng.uniform(0.35, 0.95)),
                    "ball_observed": not missed,
                }
            )
        pred["ball_interpolated"] = False
        gt_rows.append(gt)
        pred_rows.append(pred)
    writer.release()

    gt_table = pd.DataFrame(gt_rows)
    raw_table = pd.DataFrame(pred_rows)
    smooth_table = smooth_predictions(raw_table, 5)
    gt_table.to_csv(output_dir / "ground_truth.csv", index=False)
    raw_table.to_csv(output_dir / "predictions_raw.csv", index=False)
    smooth_table.to_csv(output_dir / "predictions_smooth_w5.csv", index=False)
    airborne = smooth_table[
        (smooth_table.frame_idx >= release) & (smooth_table.frame_idx <= flight_end)
    ]
    valid = np.isfinite(airborne.ball_x) & np.isfinite(airborne.ball_y)
    trajectory = fit_quadratic(
        airborne.loc[valid, "ball_x"].to_numpy(),
        airborne.loc[valid, "ball_y"].to_numpy(),
        height,
        method="ransac",
    )
    render_video(
        video_path,
        smooth_table,
        output_dir / "synthetic_annotated.mp4",
        trajectory,
        trajectory_start_frame=release,
    )
    (output_dir / "SYNTHETIC_ONLY.txt").write_text(
        "Generated data for software smoke tests only. Do not report these metrics as project findings.\n",
        encoding="utf-8",
    )
    return output_dir
