"""Which joint angle each exercise uses, and where its bottom and top are."""

from dataclasses import dataclass

# COCO keypoint indices used by YOLO pose models
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16


@dataclass(frozen=True)
class Exercise:
    name: str
    joint: str  # name of the measured angle, shown on the video
