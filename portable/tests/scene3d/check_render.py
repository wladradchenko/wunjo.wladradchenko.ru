# SPDX-License-Identifier: GPL-3.0-only
"""Smoke test for a packaged Wunjo executable, using the actual Qt/FFmpeg worker.

Run with the Python environment of data/scene3d/build.py:
    python tests/scene3d/check_render.py /path/to/wunjo --ffmpeg /path/to/ffmpeg

For split build/render environments, pass --glb pointing to cuts.js baked
at 25 fps, 9 frames, 16:9. No open project or Blender installation is needed.
On a Vulkan-enabled Linux build, repeat with WUNJO_SCENE_RHI=vulkan to
exercise the optional export backend without switching the timeline monitor.
"""
import argparse
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile


def check(editor, ffmpeg, path, folder, board):
    width, height = 384, 216
    output = folder / ("board.png" if board else "clip.mp4")
    spec = dict(width=width, height=height, frames=9, fps=25, aspect=16/9,
                preview=path.resolve().as_uri(), output=str(output), builtin=True,
                board=board, ffmpeg=ffmpeg)
    subprocess.run([editor, "--wunjo-scene-frames"], input=json.dumps(spec).encode(),
                   check=True, timeout=90, stdout=subprocess.DEVNULL)
    pixels = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(output), "-an",
                                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=30)
    # Board tiles include a 24-pixel time label under each image.
    stride = 3*width if board else width
    rows = 3*(height+24) if board else 9*height
    if len(pixels) != rows*stride*3:
        raise AssertionError(f"Unexpected frame count or dimensions for {output.name}")
    for frame in range(9):
        row, col = divmod(frame, 3)
        x = width//2 + (col*width if board else 0)
        y = height//2 + (row*(height+24) if board else frame*height)
        start = (y*stride+x)*3
        rgb = pixels[start:start+3]
        if rgb[row] < 120 or rgb[row] < max(rgb[:row]+rgb[row+1:])+50:
            raise AssertionError(f"{output.name} frame {frame} has wrong camera: {tuple(rgb)}")
        marker = start - round(height*.3)*stride*3
        if min(pixels[marker:marker+3]) < 140:
            raise AssertionError(f"{output.name} frame {frame} missing top marker, check image orientation")
    print(f"{output.name} passed all 9 frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("editor")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--glb", type=Path)
    args = parser.parse_args()
    ffmpeg = shutil.which(args.ffmpeg)
    if not ffmpeg:
        parser.error("FFmpeg executable missing")
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        path = args.glb
        if path is None:
            here = Path(__file__).resolve().parent
            build = runpy.run_path(str(here.parents[1] / "data/scene3d/build.py"))["build"]
            path = folder / "cuts.glb"
            build(dict(id="4"*32, fps=25, frames=9, aspect=16/9,
                       source=(here / "cuts.js").read_text(encoding="utf-8")), path)
        for board in (True, False):
            check(args.editor, ffmpeg, path, folder, board)


if __name__ == "__main__":
    main()
