import math

import numpy as np
import pytest

from repcount.geometry import joint_angle, pick_angle


@pytest.mark.parametrize(
    ("a", "b", "c", "expected"),
    [
        ((1, 0), (0, 0), (0, 1), 90.0),  # right angle
        ((-1, 0), (0, 0), (1, 0), 180.0),  # straight joint
        ((1, 0), (0, 0), (2, 0), 0.0),  # fully folded
        ((1, 0), (0, 0), (1, 1), 45.0),
        ((10, 5), (10, 0), (15, 0), 90.0),  # not at the origin
    ],
)
def test_joint_angle(a, b, c, expected):
    assert joint_angle(a, b, c) == pytest.approx(expected, abs=1e-6)


def test_joint_angle_ignores_order_of_outer_points():
    assert joint_angle((3, 1), (0, 0), (-2, 5)) == pytest.approx(joint_angle((-2, 5), (0, 0), (3, 1)))


def test_joint_angle_ignores_scale():
    assert joint_angle((1, 2), (0, 0), (3, -1)) == pytest.approx(joint_angle((100, 200), (0, 0), (30, -10)))


def test_joint_angle_zero_length_is_nan():
    assert math.isnan(joint_angle((0, 0), (0, 0), (1, 1)))


def _person(conf_left, conf_right):
    """17 keypoints; left knee bent to 90 degrees, right leg straight."""
    kp = np.zeros((17, 3))
    kp[11, :2], kp[13, :2], kp[15, :2] = (0, 0), (0, 10), (10, 10)  # left hip, knee, ankle
    kp[12, :2], kp[14, :2], kp[16, :2] = (50, 0), (50, 10), (50, 20)  # right hip, knee, ankle
    kp[[11, 13, 15], 2] = conf_left
    kp[[12, 14, 16], 2] = conf_right
    return kp


KNEES = ((11, 13, 15), (12, 14, 16))


def test_pick_angle_uses_the_more_confident_side():
    assert pick_angle(_person(0.9, 0.6), KNEES) == pytest.approx(90)
    assert pick_angle(_person(0.6, 0.9), KNEES) == pytest.approx(180)


def test_pick_angle_skips_side_with_one_weak_point():
    kp = _person(0.9, 0.95)
    kp[16, 2] = 0.1  # right ankle not seen
    assert pick_angle(kp, KNEES) == pytest.approx(90)


def test_pick_angle_nan_when_nothing_is_visible():
    assert math.isnan(pick_angle(_person(0.2, 0.3), KNEES))
