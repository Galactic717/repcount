"""Download the test clips listed in data/clips.json from Wikimedia Commons into data/clips/."""

import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
