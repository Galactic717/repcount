"""Download the test clips listed in data/clips.json from Wikimedia Commons into data/clips/."""

import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    dest = ROOT / "data" / "clips"
    dest.mkdir(parents=True, exist_ok=True)
    for clip in json.loads((ROOT / "data" / "clips.json").read_text()):
        path = dest / clip["file"]
        if path.exists():
            print(f"have {path.name}")
            continue
        # Wikimedia asks scripts to send a User-Agent and not to download in parallel
        req = urllib.request.Request(clip["url"], headers={"User-Agent": "repcount-get-clips/0.1"})
        with urllib.request.urlopen(req) as r:
            path.write_bytes(r.read())
        print(f"got {path.name} ({path.stat().st_size / 1e6:.1f} MB, {clip['license']}, {clip['author']})")
        time.sleep(5)


if __name__ == "__main__":
    main()
