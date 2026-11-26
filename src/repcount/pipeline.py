"""Video loop: YOLO pose with ByteTrack, one rep counter per tracked person."""

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

from .counter import RepCounter
from .exercises import EXERCISES
from .geometry import pick_angle


@dataclass
class Person:
    counter: RepCounter
    seen: int = 0  # frames where the joint angle could be measured
