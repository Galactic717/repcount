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
    sides: tuple  # (a, b, c) keypoint triple for the left and the right side
    down_below: float  # degrees
    up_above: float  # degrees


# Thresholds were set from how the movement is usually judged, before any clip was run:
# a squat counts when the knee bends to about 90-100 degrees, a push-up when the elbow
# reaches about 90 degrees. A straight joint is about 180 degrees.
EXERCISES = {
    "squat": Exercise("squat", "knee", ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)), 100, 150),
    "pushup": Exercise("pushup", "elbow", ((L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)), 90, 150),
}
