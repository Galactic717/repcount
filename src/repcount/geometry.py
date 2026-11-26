"""Joint angles from 2D keypoints."""

import numpy as np


def joint_angle(a, b, c) -> float:
    """Angle at point b between the segments b-a and b-c, in degrees (0 to 180).

    Returns nan when one of the segments has zero length.
    """
    ba = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    bc = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm == 0:
        return float("nan")
    cos = np.clip(np.dot(ba, bc) / norm, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def pick_angle(keypoints, joints, min_conf: float = 0.5) -> float:
    """Measure one joint angle for a person, using the body side the model sees best.

    keypoints: array of shape (17, 3) with x, y and confidence for each COCO keypoint.
    joints: one (a, b, c) index triple per body side, for example the left and the
    right hip, knee and ankle. A side is used only if all three of its points have
    confidence >= min_conf. Among usable sides the one whose weakest point is the most
    confident wins. Returns nan when no side is usable.
    """
    kp = np.asarray(keypoints, dtype=float)
    best_conf, best_angle = min_conf, float("nan")
    for a, b, c in joints:
        conf = kp[[a, b, c], 2].min()
        if conf >= best_conf:
            best_conf, best_angle = conf, joint_angle(kp[a, :2], kp[b, :2], kp[c, :2])
    return best_angle
