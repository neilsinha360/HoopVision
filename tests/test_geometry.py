import math

import numpy as np

from hoopvision.geometry import joint_angle_degrees, normalized_error


def test_joint_angle_right_angle() -> None:
    assert joint_angle_degrees((1, 0), (0, 0), (0, 1)) == 90.0


def test_joint_angle_straight() -> None:
    assert joint_angle_degrees((-1, 0), (0, 0), (1, 0)) == 180.0


def test_joint_angle_missing_and_degenerate() -> None:
    assert math.isnan(joint_angle_degrees((np.nan, 0), (0, 0), (1, 0)))
    assert math.isnan(joint_angle_degrees((0, 0), (0, 0), (1, 0)))


def test_normalized_error_uses_frame_diagonal() -> None:
    result = normalized_error(np.array([5.0]), np.array([3.0]), np.array([4.0]))
    np.testing.assert_allclose(result, [1.0])
