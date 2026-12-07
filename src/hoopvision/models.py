"""Thin wrappers around pretrained Ultralytics models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import joint_angle_degrees

COCO_KEYPOINTS = {
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}
JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


@dataclass
class BallTracker:
    """Associate detections by nearest-neighbor continuity without fabricating misses."""

    max_jump_fraction: float = 0.20
    reset_after_missing: int = 8
    previous_center: np.ndarray | None = None
    missing_frames: int = 0

    def select(
        self, candidates: list[dict[str, float]], frame_diagonal: float
    ) -> dict[str, float] | None:
        if not candidates:
            self.missing_frames += 1
            if self.missing_frames > self.reset_after_missing:
                self.previous_center = None
            return None
        if self.previous_center is None:
            chosen = max(candidates, key=lambda item: item["confidence"])
        else:
            distances = [
                np.linalg.norm(np.array([item["x"], item["y"]]) - self.previous_center)
                for item in candidates
            ]
            index = int(np.argmin(distances))
            if distances[index] > self.max_jump_fraction * frame_diagonal:
                self.missing_frames += 1
                if self.missing_frames > self.reset_after_missing:
                    self.previous_center = None
                return None
            chosen = candidates[index]
        self.previous_center = np.array([chosen["x"], chosen["y"]], dtype=float)
        self.missing_frames = 0
        return chosen


class UltralyticsPredictor:
    """Run YOLO pose and COCO sports-ball detection on a frame."""

    def __init__(
        self,
        pose_weights: str = "yolo11n-pose.pt",
        detector_weights: str = "yolo11n.pt",
        device: str = "mps",
        image_size: int = 960,
        pose_confidence: float = 0.25,
        ball_confidence: float = 0.10,
        shooting_side: str = "right",
        max_ball_jump_fraction: float = 0.20,
    ) -> None:
        if shooting_side not in {"left", "right"}:
            raise ValueError("shooting_side must be 'left' or 'right'")
        from ultralytics import YOLO

        self.pose_model = YOLO(pose_weights)
        self.detector_model = YOLO(detector_weights)
        self.device = device
        self.image_size = image_size
        self.pose_confidence = pose_confidence
        self.ball_confidence = ball_confidence
        self.shooting_side = shooting_side
        self.ball_tracker = BallTracker(max_jump_fraction=max_ball_jump_fraction)
        names = self.detector_model.names
        self.ball_class = next(
            (int(index) for index, name in names.items() if name == "sports ball"), 32
        )

    def _predict(self, model, frame: np.ndarray, confidence: float, classes=None):
        return model.predict(
            frame,
            imgsz=self.image_size,
            conf=confidence,
            device=self.device,
            classes=classes,
            verbose=False,
        )[0]

    def pose(self, frame: np.ndarray) -> dict[str, float | bool]:
        output: dict[str, float | bool] = {}
        result = self._predict(self.pose_model, frame, self.pose_confidence, classes=[0])
        if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
            for joint in JOINTS:
                output.update({f"{joint}_x": np.nan, f"{joint}_y": np.nan, f"{joint}_conf": np.nan})
            output.update(
                {"pose_observed": False, "elbow_angle_deg": np.nan, "knee_angle_deg": np.nan}
            )
            return output

        boxes = result.boxes.xyxy.detach().cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        person_index = int(np.argmax(areas))
        xy = result.keypoints.xy[person_index].detach().cpu().numpy()
        conf_tensor = result.keypoints.conf
        conf = (
            conf_tensor[person_index].detach().cpu().numpy()
            if conf_tensor is not None
            else np.ones(len(xy), dtype=float)
        )
        for joint in JOINTS:
            index = COCO_KEYPOINTS[f"{self.shooting_side}_{joint}"]
            point = xy[index]
            confidence = float(conf[index])
            valid = confidence >= self.pose_confidence
            output[f"{joint}_x"] = float(point[0]) if valid else np.nan
            output[f"{joint}_y"] = float(point[1]) if valid else np.nan
            output[f"{joint}_conf"] = confidence
        output["pose_observed"] = True
        output["elbow_angle_deg"] = joint_angle_degrees(
            (output["shoulder_x"], output["shoulder_y"]),
            (output["elbow_x"], output["elbow_y"]),
            (output["wrist_x"], output["wrist_y"]),
        )
        output["knee_angle_deg"] = joint_angle_degrees(
            (output["hip_x"], output["hip_y"]),
            (output["knee_x"], output["knee_y"]),
            (output["ankle_x"], output["ankle_y"]),
        )
        return output

    def ball(self, frame: np.ndarray) -> dict[str, float | bool]:
        height, width = frame.shape[:2]
        result = self._predict(
            self.detector_model, frame, self.ball_confidence, classes=[self.ball_class]
        )
        candidates: list[dict[str, float]] = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            confidences = result.boxes.conf.detach().cpu().numpy()
            for box, confidence in zip(boxes, confidences, strict=True):
                candidates.append(
                    {
                        "x": float((box[0] + box[2]) / 2),
                        "y": float((box[1] + box[3]) / 2),
                        "confidence": float(confidence),
                        "x1": float(box[0]),
                        "y1": float(box[1]),
                        "x2": float(box[2]),
                        "y2": float(box[3]),
                    }
                )
        selected = self.ball_tracker.select(candidates, float(np.hypot(width, height)))
        if selected is None:
            return {
                "ball_x": np.nan,
                "ball_y": np.nan,
                "ball_conf": np.nan,
                "ball_x1": np.nan,
                "ball_y1": np.nan,
                "ball_x2": np.nan,
                "ball_y2": np.nan,
                "ball_observed": False,
                "ball_interpolated": False,
            }
        return {
            "ball_x": selected["x"],
            "ball_y": selected["y"],
            "ball_conf": selected["confidence"],
            "ball_x1": selected["x1"],
            "ball_y1": selected["y1"],
            "ball_x2": selected["x2"],
            "ball_y2": selected["y2"],
            "ball_observed": True,
            "ball_interpolated": False,
        }

    def frame(self, frame: np.ndarray) -> dict[str, float | bool]:
        return {**self.pose(frame), **self.ball(frame)}
