# SPDX-License-Identifier: GPL-3.0-only
# /// script
# requires-python = ">=3.10"
# dependencies = ["quickjs-ng==0.18.0.2", "resvg-py==0.5.0", "psutil>=5.9"]
# ///
"""Measure complete silent MOV renders with a fixed scene and varying duration."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

CHART = Path(__file__).resolve().parent / "fixtures/chart"
ROOT = Path(__file__).resolve().parents[2] / "portable/data/motion"


def benchmark(args, seconds):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "chart.mov"
        files = {p.relative_to(CHART).as_posix(): p.read_text(encoding="utf-8")
                 for p in CHART.rglob("*") if p.suffix in {".js", ".jsx", ".json"}}
        files["motion.json"] = json.dumps({"seconds": seconds})
        command = [args.python, str(ROOT / "render.py"), "-", "--output", str(output),
                   "--width", str(args.width), "--height", str(args.height),
                   "--fps", str(args.fps), "--jobs", str(args.jobs)]
        start = time.perf_counter()
        peak = 0
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as proc:
            proc.stdin.write(json.dumps(files).encode())
            proc.stdin.close()
            parent = psutil.Process(proc.pid)
            while proc.poll() is None:
                rss = 0
                for child in [parent, *parent.children(recursive=True)]:
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, rss)
                time.sleep(.05)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, command)
        elapsed = time.perf_counter() - start
        frames = int(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
            "-of", "csv=p=0", str(output)]))
        if frames != seconds * args.fps:
            raise RuntimeError(f"Expected {seconds * args.fps} frames, got {frames}")
        print(f"{seconds:6} {frames:8} {elapsed:9.2f} {frames/elapsed:9.1f} "
              f"{peak/2**20:12.1f} {output.stat().st_size/2**20:9.2f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seconds", nargs="+", type=int)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--python", default=sys.executable)
    options = parser.parse_args()
    print("     s   frames    wall_s       fps peak_RSS_MiB   MOV_MiB", flush=True)
    for duration in options.seconds:
        benchmark(options, duration)
