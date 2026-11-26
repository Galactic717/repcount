"""Joint angles from 2D keypoints."""

import numpy as np


def joint_angle(a, b, c) -> float:
    """Angle at point b between the segments b-a and b-c, in degrees (0 to 180).

