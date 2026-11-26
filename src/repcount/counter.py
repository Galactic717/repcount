"""Rep counting from a joint angle signal."""

import math
from collections import deque
from statistics import median


class RepCounter:
    """Counts reps as up, then down, then up again, with a gap between the two thresholds.

    A rep starts when the smoothed angle drops below `down_below` and is counted when it
    climbs back above `up_above`. Angles between the two thresholds change nothing, so
    keypoint jitter around one threshold cannot add extra reps (hysteresis). The state
    starts as unknown, so a video that begins at the bottom of a squat does not count a
    rep until the person has been seen at the top.
    """

    def __init__(self, down_below: float, up_above: float, window: int = 5):
        if down_below >= up_above:
            raise ValueError("down_below must be smaller than up_above")
        self.down_below = down_below
        self.up_above = up_above
        self.recent = deque(maxlen=window)  # last raw angles, for a median filter
        self.state = None  # None (unknown), "up" or "down"
        self.count = 0
        self.rep_frames = []  # frame index of the lowest point of each counted rep
        self._low_angle = math.inf
        self._low_frame = -1

    def update(self, frame: int, angle: float) -> bool:
        """Feed the angle measured on one frame. Returns True when this frame completes a rep."""
        if math.isnan(angle):
            return False  # person or joint not visible: keep the state as it was
        self.recent.append(angle)
        smooth = median(self.recent)

        if self.state == "down":
            if smooth < self._low_angle:
                self._low_angle, self._low_frame = smooth, frame
            if smooth > self.up_above:
                self.state = "up"
                self.count += 1
                self.rep_frames.append(self._low_frame)
                return True
        elif smooth > self.up_above:
            self.state = "up"
        elif self.state == "up" and smooth < self.down_below:
            self.state = "down"
            self._low_angle, self._low_frame = smooth, frame
        return False
