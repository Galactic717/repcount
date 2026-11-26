"""Command line entry point: repcount VIDEO --exercise squat --out annotated.mp4"""

import argparse

from .exercises import EXERCISES


def main(argv=None):
    p = argparse.ArgumentParser(prog="repcount", description="Count squats or push-ups in a video.")
