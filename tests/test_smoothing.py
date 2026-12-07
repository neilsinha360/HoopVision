import numpy as np
import pandas as pd
import pytest

from hoopvision.smoothing import centered_nanmean, smooth_predictions


def test_centered_nanmean_boundaries_and_missing() -> None:
    values = np.array([1.0, np.nan, 5.0, 7.0])
    np.testing.assert_allclose(centered_nanmean(values, 3), [1.0, 3.0, 6.0, 6.0])


def test_even_window_rejected() -> None:
    with pytest.raises(ValueError):
        centered_nanmean(np.arange(5), 4)


def test_smoothing_marks_interpolation() -> None:
    rows = []
    for frame in range(3):
        row = {"frame_idx": frame}
        for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
            row[f"{joint}_x"] = np.nan if frame == 1 else float(frame)
            row[f"{joint}_y"] = np.nan if frame == 1 else float(frame + 1)
            row[f"{joint}_conf"] = 0.0 if frame == 1 else 1.0
        row.update(
            {
                "ball_x": np.nan if frame == 1 else float(frame),
                "ball_y": np.nan if frame == 1 else float(frame),
                "ball_observed": frame != 1,
            }
        )
        rows.append(row)
    result = smooth_predictions(pd.DataFrame(rows), 3)
    assert bool(result.loc[1, "ball_interpolated"])
    assert not bool(result.loc[1, "ball_observed"])
    assert bool(result.loc[1, "elbow_interpolated"])
