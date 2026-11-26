"""Command line entry point: repcount VIDEO --exercise squat --out annotated.mp4"""

import argparse

from .exercises import EXERCISES


def main(argv=None):
    p = argparse.ArgumentParser(prog="repcount", description="Count squats or push-ups in a video.")
    p.add_argument("video", help="input video file")
    p.add_argument("--exercise", choices=sorted(EXERCISES), default="squat")
    p.add_argument("--out", help="write an annotated video here (.mp4)")
    p.add_argument("--model", default="yolo26s-pose.pt", help="Ultralytics pose weights")
    p.add_argument("--device", default=None, help="'cpu' or a CUDA index such as '0' (default: GPU if found)")
    p.add_argument("--imgsz", type=int, default=640, help="model input size in pixels")
    args = p.parse_args(argv)

    import torch  # imported here so that --help works fast

    from .pipeline import run

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    res = run(args.video, args.exercise, args.model, device, args.out, args.imgsz)
    print(f"{res.reps} {args.exercise} reps (track id {res.main_id})")
    print(f"rep bottoms at: {', '.join(f'{t:.1f}s' for t in res.rep_times) or '-'}")
    print(
        f"{res.frames} frames in {res.seconds:.1f}s: {res.frames / res.seconds:.1f} FPS end to end, "
        f"{res.model_ms:.1f} ms model time per frame on {device}"
    )


if __name__ == "__main__":
    main()
