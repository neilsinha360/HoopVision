"""Small OpenCV-based workflow for extracting and manually labeling frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .smoothing import JOINTS

LABELS = (*JOINTS, "ball")


def extract_frames(video: Path, output_dir: Path, count: int = 50) -> Path:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    indices = np.unique(np.linspace(0, max(0, total - 1), min(count, total), dtype=int))
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame_index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()
        if not ok:
            continue
        filename = f"{video.stem}_frame_{frame_index:06d}.png"
        cv2.imwrite(str(output_dir / filename), frame)
        rows.append(
            {
                "video_id": video.stem,
                "video_path": str(video.resolve()),
                "frame_idx": int(frame_index),
                "timestamp_s": frame_index / fps,
                "width": width,
                "height": height,
                "image_path": str((output_dir / filename).resolve()),
            }
        )
    capture.release()
    manifest = output_dir / "frames.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def annotate_manifest(manifest_csv: Path, output_csv: Path) -> Path:
    """Label frames with clicks. Keys: v visible, o occluded, m missing, u undo, q save/quit."""
    manifest = pd.read_csv(manifest_csv)
    existing = pd.read_csv(output_csv) if output_csv.exists() else pd.DataFrame()
    completed = set(zip(existing.get("video_id", []), existing.get("frame_idx", []), strict=False))
    output_rows = existing.to_dict(orient="records")
    window = "HoopVision annotation"

    for manifest_row in manifest.itertuples(index=False):
        if (manifest_row.video_id, manifest_row.frame_idx) in completed:
            continue
        image = cv2.imread(manifest_row.image_path)
        if image is None:
            continue
        state: dict[str, object] = {"index": 0, "status": "visible", "points": {}}

        def click(event, x, y, flags, userdata, annotation_state=state):
            del flags, userdata
            if event == cv2.EVENT_LBUTTONDOWN and annotation_state["index"] < len(LABELS):
                label = LABELS[annotation_state["index"]]
                annotation_state["points"][label] = (
                    float(x),
                    float(y),
                    annotation_state["status"],
                )
                annotation_state["index"] += 1
                annotation_state["status"] = "visible"

        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window, click)
        quit_early = False
        while state["index"] < len(LABELS):
            display = image.copy()
            for label, (x, y, status) in state["points"].items():
                color = (0, 255, 0) if status == "visible" else (0, 165, 255)
                cv2.circle(display, (int(x), int(y)), 6, color, -1)
                cv2.putText(
                    display,
                    label,
                    (int(x) + 7, int(y) - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
            current = LABELS[state["index"]]
            instructions = (
                f"Label: {current} | click/v visible, o occluded, m missing, u undo, q save+quit"
            )
            cv2.rectangle(display, (0, 0), (display.shape[1], 42), (0, 0, 0), -1)
            cv2.putText(
                display, instructions, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2
            )
            cv2.imshow(window, display)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("o"):
                state["status"] = "occluded"
            elif key == ord("v"):
                state["status"] = "visible"
            elif key == ord("m"):
                state["points"][current] = (np.nan, np.nan, "missing")
                state["index"] += 1
                state["status"] = "visible"
            elif key == ord("u") and state["index"] > 0:
                state["index"] -= 1
                state["points"].pop(LABELS[state["index"]], None)
            elif key == ord("q"):
                quit_early = True
                break
        if quit_early:
            pd.DataFrame(output_rows).to_csv(output_csv, index=False)
            cv2.destroyAllWindows()
            return output_csv
        row = {
            field: getattr(manifest_row, field)
            for field in ("video_id", "frame_idx", "timestamp_s", "width", "height")
        }
        for label in LABELS:
            x, y, status = state["points"][label]
            row.update({f"{label}_x": x, f"{label}_y": y, f"{label}_status": status})
        output_rows.append(row)
        pd.DataFrame(output_rows).to_csv(output_csv, index=False)
    cv2.destroyAllWindows()
    return output_csv
