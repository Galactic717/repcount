import math

import numpy as np
import pytest

from repcount.geometry import joint_angle, pick_angle


@pytest.mark.parametrize(
    ("a", "b", "c", "expected"),
    [
