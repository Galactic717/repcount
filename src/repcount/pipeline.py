"""Video loop: YOLO pose with ByteTrack, one rep counter per tracked person."""

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

