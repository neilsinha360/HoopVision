import numpy as np

from hoopvision.trajectory import fit_quadratic, fit_time_trajectory, held_out_errors


def test_quadratic_fit_respects_image_coordinate_conversion() -> None:
    x = np.linspace(0, 10, 20)
    y_up = -0.5 * x**2 + 4 * x + 20
    image_y = 100 - y_up
    trajectory = fit_quadratic(x, image_y, frame_height=100)
    np.testing.assert_allclose([trajectory.a, trajectory.b, trajectory.c], [-0.5, 4, 20], atol=1e-9)
    np.testing.assert_allclose(held_out_errors(trajectory, x, image_y), 0, atol=1e-8)


def test_ransac_rejects_large_outlier() -> None:
    x = np.linspace(0, 20, 21)
    image_y = 200 - (-0.2 * x**2 + 5 * x + 20)
    image_y[10] += 100
    trajectory = fit_quadratic(x, image_y, 200, method="ransac", ransac_threshold_px=2)
    assert trajectory.inlier_count == 20
    np.testing.assert_allclose([trajectory.a, trajectory.b, trajectory.c], [-0.2, 5, 20], atol=1e-8)


def test_time_trajectory() -> None:
    time = np.arange(6, dtype=float)
    result = fit_time_trajectory(time, 2 * time + 3, time**2 - time + 7)
    np.testing.assert_allclose(result["x_of_t"], [2, 3])
    np.testing.assert_allclose(result["image_y_of_t"], [1, -1, 7])
