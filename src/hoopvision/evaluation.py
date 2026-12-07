"""Ground-truth evaluation and controlled smoothing-window ablations."""

from __future__ import annotations

import json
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

from .geometry import euclidean_error, joint_angle_degrees
from .smoothing import JOINTS, smooth_predictions
from .trajectory import fit_quadratic, held_out_errors


def _valid_gt(gt: pd.DataFrame, item: str) -> np.ndarray:
    valid = np.isfinite(gt[f"{item}_x"]) & np.isfinite(gt[f"{item}_y"])
    status = f"{item}_status"
    if status in gt:
        valid &= gt[status].fillna("missing").isin(["visible", "occluded"]).to_numpy()
    return valid


def _mae(predicted: np.ndarray, target: np.ndarray) -> float:
    values = np.abs(np.asarray(predicted, dtype=float) - np.asarray(target, dtype=float))
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def _rmse(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.nanmean(values**2))) if np.isfinite(values).any() else float("nan")


def _angle_series(table: pd.DataFrame, first: str, vertex: str, third: str) -> np.ndarray:
    return np.array(
        [
            joint_angle_degrees(
                (getattr(row, f"{first}_x"), getattr(row, f"{first}_y")),
                (getattr(row, f"{vertex}_x"), getattr(row, f"{vertex}_y")),
                (getattr(row, f"{third}_x"), getattr(row, f"{third}_y")),
            )
            for row in table.itertuples()
        ]
    )


def evaluate_configuration(
    gt: pd.DataFrame, prediction: pd.DataFrame, name: str
) -> dict[str, float | str]:
    merged = gt.merge(
        prediction, on=["video_id", "frame_idx"], how="left", suffixes=("_gt", "_pred")
    )
    metrics: dict[str, float | str] = {"configuration": name}
    all_errors: list[np.ndarray] = []
    coverages: list[float] = []
    for joint in JOINTS:
        gt_joint = pd.DataFrame(
            {
                f"{joint}_x": merged[f"{joint}_x_gt"],
                f"{joint}_y": merged[f"{joint}_y_gt"],
                **(
                    {f"{joint}_status": merged[f"{joint}_status"]}
                    if f"{joint}_status" in merged
                    else {}
                ),
            }
        )
        valid = _valid_gt(gt_joint, joint)
        predicted_valid = np.isfinite(merged[f"{joint}_x_pred"]) & np.isfinite(
            merged[f"{joint}_y_pred"]
        )
        coverages.append(float(predicted_valid[valid].mean()) if valid.any() else np.nan)
        error = euclidean_error(
            merged[f"{joint}_x_pred"],
            merged[f"{joint}_y_pred"],
            merged[f"{joint}_x_gt"],
            merged[f"{joint}_y_gt"],
        )
        error[~valid] = np.nan
        all_errors.append(error)
        metrics[f"{joint}_localization_mae_px"] = (
            float(np.nanmean(error)) if np.isfinite(error).any() else np.nan
        )
    stacked = np.concatenate(all_errors)
    metrics["keypoint_localization_mae_px"] = (
        float(np.nanmean(stacked)) if np.isfinite(stacked).any() else np.nan
    )
    metrics["keypoint_coverage"] = float(np.nanmean(coverages))

    gt_pose = pd.DataFrame(
        {f"{joint}_{axis}": merged[f"{joint}_{axis}_gt"] for joint in JOINTS for axis in ("x", "y")}
    )
    pred_pose = pd.DataFrame(
        {
            f"{joint}_{axis}": merged[f"{joint}_{axis}_pred"]
            for joint in JOINTS
            for axis in ("x", "y")
        }
    )
    gt_elbow = _angle_series(gt_pose, "shoulder", "elbow", "wrist")
    gt_knee = _angle_series(gt_pose, "hip", "knee", "ankle")
    pred_elbow = _angle_series(pred_pose, "shoulder", "elbow", "wrist")
    pred_knee = _angle_series(pred_pose, "hip", "knee", "ankle")
    metrics["elbow_angle_mae_deg"] = _mae(pred_elbow, gt_elbow)
    metrics["knee_angle_mae_deg"] = _mae(pred_knee, gt_knee)
    metrics["angle_second_difference_deg"] = (
        float(
            np.nanmean(
                np.concatenate([np.abs(np.diff(pred_elbow, n=2)), np.abs(np.diff(pred_knee, n=2))])
            )
        )
        if len(pred_elbow) >= 3
        else np.nan
    )

    gt_ball = pd.DataFrame(
        {
            "ball_x": merged["ball_x_gt"],
            "ball_y": merged["ball_y_gt"],
            **({"ball_status": merged["ball_status"]} if "ball_status" in merged else {}),
        }
    )
    valid_ball = _valid_gt(gt_ball, "ball")
    detected_ball = np.isfinite(merged["ball_x_pred"]) & np.isfinite(merged["ball_y_pred"])
    metrics["ball_detection_coverage"] = (
        float(detected_ball[valid_ball].mean()) if valid_ball.any() else np.nan
    )
    ball_error = euclidean_error(
        merged["ball_x_pred"], merged["ball_y_pred"], merged["ball_x_gt"], merged["ball_y_gt"]
    )
    ball_error[~valid_ball] = np.nan
    metrics["ball_localization_mae_px_detected"] = (
        float(np.nanmean(ball_error)) if np.isfinite(ball_error).any() else np.nan
    )
    metrics["ball_localization_rmse_px_detected"] = _rmse(ball_error)
    xy = merged[["ball_x_pred", "ball_y_pred"]].to_numpy(dtype=float)
    acceleration = (
        np.linalg.norm(np.diff(xy, n=2, axis=0), axis=1) if len(xy) >= 3 else np.array([])
    )
    metrics["ball_second_difference_px"] = (
        float(np.nanmean(acceleration)) if np.isfinite(acceleration).any() else np.nan
    )
    return metrics


def _trajectory_metrics(
    gt: pd.DataFrame, prediction: pd.DataFrame, method: str
) -> dict[str, float | str | bool]:
    merged = gt.merge(
        prediction, on=["video_id", "frame_idx"], how="left", suffixes=("_gt", "_pred")
    )
    valid = _valid_gt(
        pd.DataFrame(
            {
                "ball_x": merged["ball_x_gt"],
                "ball_y": merged["ball_y_gt"],
                **({"ball_status": merged["ball_status"]} if "ball_status" in merged else {}),
            }
        ),
        "ball",
    )
    valid &= np.isfinite(merged["ball_x_pred"]) & np.isfinite(merged["ball_y_pred"])
    if "ball_phase" in merged:
        valid &= merged["ball_phase"].eq("airborne").to_numpy()
    indices = np.flatnonzero(valid)
    result: dict[str, float | str | bool] = {
        "trajectory_method": method,
        "trajectory_fit_success": False,
    }
    if len(indices) < 7:
        result["trajectory_failure_reason"] = "Need at least seven matched annotated positions"
        return result
    train, test = indices[::2], indices[1::2]
    try:
        trajectory = fit_quadratic(
            merged.loc[train, "ball_x_pred"].to_numpy(),
            merged.loc[train, "ball_y_pred"].to_numpy(),
            frame_height=float(merged["height_gt"].dropna().iloc[0]),
            method=method,
        )
        error = held_out_errors(
            trajectory,
            merged.loc[test, "ball_x_gt"].to_numpy(),
            merged.loc[test, "ball_y_gt"].to_numpy(),
        )
        result.update(
            {
                "trajectory_fit_success": True,
                "trajectory_heldout_mae_px": float(np.mean(error)),
                "trajectory_heldout_rmse_px": _rmse(error),
                "trajectory_train_count": len(train),
                "trajectory_test_count": len(test),
            }
        )
    except ValueError as error:
        result["trajectory_failure_reason"] = str(error)
    return result


def run_evaluation(
    ground_truth_csv: Path,
    raw_predictions_csv: Path,
    output_dir: Path,
    windows: tuple[int, ...] = (1, 3, 5, 9),
    keypoint_confidence: float = 0.25,
) -> Path:
    gt = pd.read_csv(ground_truth_csv)
    raw = pd.read_csv(raw_predictions_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    predictions_by_window: dict[int, pd.DataFrame] = {}
    for window in windows:
        prediction = (
            raw.copy() if window == 1 else smooth_predictions(raw, window, keypoint_confidence)
        )
        predictions_by_window[window] = prediction
        record = evaluate_configuration(
            gt, prediction, "raw" if window == 1 else f"window_{window}"
        )
        record["window"] = window
        for method in ("least_squares", "ransac"):
            trajectory = _trajectory_metrics(gt, prediction, method)
            for key, value in trajectory.items():
                record[f"{method}_{key}"] = value
        records.append(record)
    results = pd.DataFrame(records).sort_values("window")
    results.to_csv(output_dir / "smoothing_ablation.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].plot(results["window"], results["elbow_angle_mae_deg"], marker="o", label="Elbow")
    axes[0].plot(results["window"], results["knee_angle_mae_deg"], marker="o", label="Knee")
    axes[0].set_ylabel("MAE (degrees)")
    axes[0].set_title("Joint-angle accuracy")
    axes[0].legend()
    axes[1].plot(
        results["window"], results["ball_localization_mae_px_detected"], marker="o", color="#D1495B"
    )
    axes[1].set_ylabel("MAE (pixels, detected only)")
    axes[1].set_title("Ball localization")
    pose_consistency = results["angle_second_difference_deg"]
    ball_consistency = results["ball_second_difference_px"]
    axes[2].plot(
        results["window"],
        pose_consistency / pose_consistency.iloc[0],
        marker="o",
        label="Pose",
    )
    axes[2].plot(
        results["window"],
        ball_consistency / ball_consistency.iloc[0],
        marker="o",
        label="Ball",
    )
    axes[2].set_ylabel("Second difference / raw baseline")
    axes[2].set_title("Temporal consistency")
    axes[2].legend()
    for axis in axes:
        axis.set_xlabel("Centered moving-average window")
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "smoothing_ablation.png", dpi=200)
    plt.close(fig)

    summary = {
        "ground_truth": str(Path(ground_truth_csv).resolve()),
        "raw_predictions": str(Path(raw_predictions_csv).resolve()),
        "windows": list(windows),
        "important_interpretation": {
            "coverage": "fraction of valid ground-truth items with a prediction",
            "localization": "error only where a prediction exists; read together with coverage",
            "temporal_consistency": "second differences include real acceleration as well as noise",
            "trajectory": "fit on alternating matched frames and evaluated on held-out annotations",
        },
        "records": results.replace({np.nan: None}).to_dict(orient="records"),
    }
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return output_dir
