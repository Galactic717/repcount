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
