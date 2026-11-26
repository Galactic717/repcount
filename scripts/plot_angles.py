"""Plot the measured joint angle of each clip with the thresholds, hand labels and counted reps.

python scripts/plot_angles.py results/yolo26s-pose_gpu.json docs/angles.png
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from repcount.exercises import EXERCISES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(result_path, image_path):
    report = json.loads(Path(result_path).read_text())
    labels = {c["file"]: c["labels"] for c in json.loads((ROOT / "data" / "clips.json").read_text())}
