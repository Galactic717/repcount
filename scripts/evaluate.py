"""Run every clip in data/clips.json, compare the count with the hand labels and measure speed.

    python scripts/evaluate.py --device 0      # GPU
    python scripts/evaluate.py --device cpu

Writes results/<model>_<gpu|cpu>.json and prints a Markdown table.
"""

import argparse
import json
import platform
from pathlib import Path

import torch
import ultralytics

from repcount.metrics import match_reps
from repcount.pipeline import run

ROOT = Path(__file__).resolve().parents[1]


def cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def hardware(device):
    if device != "cpu":
        return torch.cuda.get_device_name(int(device))
    return f"{cpu_name()} ({torch.get_num_threads()} torch threads)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="0")
    p.add_argument("--model", default="yolo26s-pose.pt")
    p.add_argument("--tolerance", type=float, default=1.5, help="seconds between a counted and a labeled rep")
    p.add_argument("--videos", action="store_true", help="also write annotated videos to out/")
    args = p.parse_args()

    rows = []
    for clip in json.loads((ROOT / "data" / "clips.json").read_text()):
        out = ROOT / "out" / f"{Path(clip['file']).stem}.mp4" if args.videos else None
        if out:
            out.parent.mkdir(exist_ok=True)
        res = run(ROOT / "data" / "clips" / clip["file"], clip["exercise"], args.model, args.device, out)
        tp, fp, fn = match_reps(res.rep_times, clip["labels"], args.tolerance)
        main_person = res.people.get(res.main_id)
        rows.append(
            {
                "clip": clip["file"],
                "exercise": clip["exercise"],
                "labeled": len(clip["labels"]),
                "counted": res.reps,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "rep_times": [round(t, 2) for t in res.rep_times],
                "frames": res.frames,
                "fps_end_to_end": round(res.frames / res.seconds, 1),
                "model_ms": round(res.model_ms, 2),
                "track_ids": len(res.people),
                "angles": {f: round(a, 1) for f, a in main_person.angles.items()} if main_person else {},
                "video_fps": res.fps,
            }
        )
        r = rows[-1]
        print(f"{r['clip']}: counted {r['counted']} of {r['labeled']}, {r['fps_end_to_end']} FPS", flush=True)

    total = {k: sum(r[k] for r in rows) for k in ("labeled", "counted", "tp", "fp", "fn", "frames")}
    total["exact_clips"] = sum(r["counted"] == r["labeled"] for r in rows)
    total["mean_model_ms"] = round(sum(r["model_ms"] * r["frames"] for r in rows) / total["frames"], 2)
    report = {
        "model": args.model,
        "device": args.device,
        "hardware": hardware(args.device),
        "versions": {"torch": torch.__version__, "ultralytics": ultralytics.__version__},
        "tolerance_s": args.tolerance,
        "total": total,
        "clips": rows,
    }
    name = f"{Path(args.model).stem}_{'cpu' if args.device == 'cpu' else 'gpu'}.json"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / name).write_text(json.dumps(report, indent=1))

    print(f"\n{args.model} on {report['hardware']}\n")
    print("| clip | labeled | counted | matched | extra | missed | FPS end to end | model ms/frame |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['clip']} | {r['labeled']} | {r['counted']} | {r['tp']} | {r['fp']} | {r['fn']} "
            f"| {r['fps_end_to_end']} | {r['model_ms']} |"
        )


if __name__ == "__main__":
    main()
