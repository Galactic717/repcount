"""Rep counting from a joint angle signal."""

import math
from collections import deque
from statistics import median


class RepCounter:
    """Counts reps as up, then down, then up again, with a gap between the two thresholds.
