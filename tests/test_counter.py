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


def test_rep_is_counted_on_the_way_up_not_at_the_bottom():
    c = RepCounter(100, 150)
    events = [c.update(i, float(a)) for i, a in enumerate(squat_signal(1))]
    first = events.index(True)
    assert first > 30  # the bottom of the cosine is frame 30
    assert sum(events) == 1


def test_noise_does_not_add_reps():
    rng = np.random.default_rng(0)
    angles = squat_signal(8) + rng.normal(0, 6, size=8 * 60)
    assert run(RepCounter(100, 150), angles).count == 8


def test_jitter_around_one_threshold_is_ignored():
    # hovering around the lower threshold without ever standing up again is one rep at most
    angles = [170] * 10 + [101, 99, 101, 99, 98, 102, 97] * 10 + [170] * 10
    assert run(RepCounter(100, 150), angles).count == 1


def test_half_rep_is_not_counted():
    assert run(RepCounter(100, 150), squat_signal(3, bottom=115)).count == 0


def test_video_starting_at_the_bottom():
    # first frames are a deep squat; that half rep must not count
    angles = [80] * 20 + list(np.linspace(80, 170, 20)) + list(squat_signal(2))
    assert run(RepCounter(100, 150), angles).count == 2


def test_missing_frames_are_skipped():
    angles = squat_signal(4).tolist()
    for i in range(0, len(angles), 7):
        angles[i] = math.nan
    assert run(RepCounter(100, 150), angles).count == 4


def test_rep_frames_point_at_the_bottom():
    c = run(RepCounter(100, 150), squat_signal(3))
    assert c.rep_frames == pytest.approx([30, 90, 150], abs=3)


def test_thresholds_must_leave_a_gap():
    with pytest.raises(ValueError):
        RepCounter(150, 100)


def test_match_reps_counts_hits_misses_and_extras():
    assert match_reps([1.0, 5.2, 9.0], [1.1, 5.0, 7.0], tolerance=0.5) == (2, 1, 1)


def test_match_reps_is_one_to_one():
    # two predictions near the same label: only one can match it
    assert match_reps([2.0, 2.2], [2.1], tolerance=0.5) == (1, 1, 0)


def test_match_reps_empty():
    assert match_reps([], [1.0, 2.0], tolerance=1.0) == (0, 0, 2)
