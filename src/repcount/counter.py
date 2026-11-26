"""Rep counting from a joint angle signal."""

import math
from collections import deque
from statistics import median


class RepCounter:
    """Counts reps as up, then down, then up again, with a gap between the two thresholds.

    A rep starts when the smoothed angle drops below `down_below` and is counted when it
    climbs back above `up_above`. Angles between the two thresholds change nothing, so
