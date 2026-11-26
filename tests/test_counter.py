import math

import numpy as np
import pytest

from repcount.counter import RepCounter
from repcount.metrics import match_reps


def squat_signal(reps, frames_per_rep=60, top=170.0, bottom=80.0):
    """Knee angle that starts standing and goes down and up `reps` times (a cosine)."""
    t = np.arange(reps * frames_per_rep) / frames_per_rep
    return bottom + (top - bottom) * (0.5 + 0.5 * np.cos(2 * np.pi * t))


def run(counter, angles):
    for i, a in enumerate(angles):
        counter.update(i, float(a))
    return counter


def test_counts_clean_reps():
    assert run(RepCounter(100, 150), squat_signal(5)).count == 5
