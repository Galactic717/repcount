"""Command line entry point: repcount VIDEO --exercise squat --out annotated.mp4"""

import argparse

from .exercises import EXERCISES


def main(argv=None):
    p = argparse.ArgumentParser(prog="repcount", description="Count squats or push-ups in a video.")
    p.add_argument("video", help="input video file")
    p.add_argument("--exercise", choices=sorted(EXERCISES), default="squat")
    p.add_argument("--out", help="write an annotated video here (.mp4)")
