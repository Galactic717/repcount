import math

import numpy as np
import pytest

from repcount.counter import RepCounter
from repcount.metrics import match_reps


def squat_signal(reps, frames_per_rep=60, top=170.0, bottom=80.0):
