"""Image-plane and time-parameterized ball trajectory fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuadraticTrajectory:
    """y_up = a*x^2 + b*x + c, where y_up = frame_height - image_y."""

    a: float
    b: float
    c: float
    frame_height: float
    method: str = "least_squares"
    inlier_count: int | None = None
    x_min: float | None = None
    x_max: float | None = None

    def predict_image_y(self, x: np.ndarray | float) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        return self.frame_height - (self.a * x_arr**2 + self.b * x_arr + self.c)

    def projected_angle_degrees(self, release_x: float) -> float:
        """Apparent image-plane launch angle relative to image horizontal."""
        slope_y_up = 2.0 * self.a * float(release_x) + self.b
        return float(np.degrees(np.arctan(slope_y_up)))

    def as_dict(self) -> dict[str, float | str | int | None]:
        return {
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "frame_height": self.frame_height,
            "method": self.method,
            "inlier_count": self.inlier_count,
            "x_min": self.x_min,
            "x_max": self.x_max,
        }


def _valid_xy(x: np.ndarray, image_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(image_y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    return x_arr[mask], y_arr[mask]


def fit_quadratic(
    x: np.ndarray,
    image_y: np.ndarray,
    frame_height: float,
    method: str = "least_squares",
    ransac_threshold_px: float = 12.0,
    ransac_iterations: int = 500,
    seed: int = 442,
) -> QuadraticTrajectory:
    """Fit a projected quadratic arc using least squares or lightweight RANSAC."""
    x_valid, y_valid = _valid_xy(x, image_y)
    if len(x_valid) < 3 or len(np.unique(x_valid)) < 3:
        raise ValueError("At least three valid positions with distinct x coordinates are required")
    y_up = float(frame_height) - y_valid
    if method == "least_squares":
        a, b, c = np.polyfit(x_valid, y_up, 2)
        return QuadraticTrajectory(
            float(a),
            float(b),
            float(c),
            frame_height,
            method,
            len(x_valid),
            float(np.min(x_valid)),
            float(np.max(x_valid)),
        )
    if method != "ransac":
        raise ValueError(f"Unknown fitting method: {method}")

    rng = np.random.default_rng(seed)
    best_mask: np.ndarray | None = None
    best_error = np.inf
    for _ in range(ransac_iterations):
        sample = rng.choice(len(x_valid), size=3, replace=False)
        if len(np.unique(x_valid[sample])) < 3:
            continue
        coeff = np.polyfit(x_valid[sample], y_up[sample], 2)
        residual = np.abs(np.polyval(coeff, x_valid) - y_up)
        mask = residual <= ransac_threshold_px
        if mask.sum() < 3:
            continue
        error = float(np.mean(residual[mask]))
        if (
            best_mask is None
            or mask.sum() > best_mask.sum()
            or (mask.sum() == best_mask.sum() and error < best_error)
        ):
            best_mask, best_error = mask, error
    if best_mask is None:
        raise ValueError("RANSAC could not find a valid quadratic trajectory")
    a, b, c = np.polyfit(x_valid[best_mask], y_up[best_mask], 2)
    return QuadraticTrajectory(
        float(a),
        float(b),
        float(c),
        frame_height,
        method,
        int(best_mask.sum()),
        float(np.min(x_valid[best_mask])),
        float(np.max(x_valid[best_mask])),
    )


def held_out_errors(
    trajectory: QuadraticTrajectory,
    x: np.ndarray,
    image_y: np.ndarray,
) -> np.ndarray:
    """Vertical pixel residuals for positions not used during fitting."""
    x_valid, y_valid = _valid_xy(x, image_y)
    return np.abs(trajectory.predict_image_y(x_valid) - y_valid)


def fit_time_trajectory(
    timestamps_s: np.ndarray, x: np.ndarray, image_y: np.ndarray
) -> dict[str, list[float]]:
    """Fit x(t) linearly and image y(t) quadratically; useful without camera calibration."""
    t = np.asarray(timestamps_s, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(image_y, dtype=float)
    mask = np.isfinite(t) & np.isfinite(x_arr) & np.isfinite(y_arr)
    if mask.sum() < 3:
        raise ValueError("At least three valid timestamped ball positions are required")
    return {
        "x_of_t": np.polyfit(t[mask], x_arr[mask], 1).tolist(),
        "image_y_of_t": np.polyfit(t[mask], y_arr[mask], 2).tolist(),
    }
