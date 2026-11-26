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
    clips = report["clips"]
    fig, axes = plt.subplots(len(clips), 1, figsize=(10, 2.3 * len(clips)), constrained_layout=True)
    for ax, clip in zip(axes, clips, strict=True):
        ex = EXERCISES[clip["exercise"]]
        frames = sorted(int(f) for f in clip["angles"])
        t = [f / clip["video_fps"] for f in frames]
        ax.plot(t, [clip["angles"][str(f)] for f in frames], ".", ms=2, color="#2a6fbb")
        ax.axhline(ex.down_below, color="#999", lw=1, ls="--")
        ax.axhline(ex.up_above, color="#999", lw=1, ls="--")
        for x in labels[clip["clip"]]:
            ax.axvline(x, color="#2e9e5b", lw=6, alpha=0.25)
        ax.plot(clip["rep_times"], [ex.down_below - 15] * len(clip["rep_times"]), "v", color="#d1495b", ms=7)
        ax.set_ylim(0, 185)
        ax.set_ylabel(f"{ex.joint} angle")
        ax.set_title(f"{clip['clip']}: {clip['counted']} counted, {clip['labeled']} labeled", fontsize=10, loc="left")
    axes[-1].set_xlabel("seconds")
    fig.suptitle("blue: measured angle, dashed: thresholds, green: hand label, red: counted rep", fontsize=9)
    fig.savefig(image_path, dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:3])
