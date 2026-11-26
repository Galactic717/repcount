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

