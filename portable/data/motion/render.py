# SPDX-License-Identifier: GPL-3.0-only
# /// script
# requires-python = ">=3.10"
# dependencies = ["quickjs-ng==0.18.0.2", "resvg-py==0.5.0"]
# ///
"""Render a React scene from a folder containing Scene.jsx, independently of the Wunjo UI."""
import argparse
import base64
from contextlib import closing
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import quickjs
import resvg_py
from media import Media

ROOT = Path(__file__).resolve().parent
MAX_SECONDS = 3600
INTER = ROOT.parent / "fonts/Inter/inter.ttf"
FONT_FILES = [str(INTER)] if INTER.is_file() else []
SVG_ELEMENTS = set("""
    g defs title desc rect circle ellipse line polyline polygon path text tspan image
    linearGradient radialGradient stop clipPath mask pattern filter feGaussianBlur
""".split())


def context():
    vm = quickjs.Context()
    vm.set_memory_limit(48 * 1024 * 1024)
    vm.set_max_stack_size(512 * 1024)
    vm.set_time_limit(1)
    return vm


def checked_svg(fragment, width, height):
    # Validate the actual output, including any markup supplied via React's
    # dangerouslySetInnerHTML. Only hand reserialized geometry to the rasterizer.
    if not isinstance(fragment, str) or len(fragment) > 5 * 1024 * 1024 or '<!' in fragment or '<?' in fragment:
        raise ValueError("Expected SVG elements only, up to 5M characters")
    root = ET.fromstring(f'<svg width="{width}" height="{height}">{fragment}</svg>')
    root.set("xmlns", "http://www.w3.org/2000/svg")
    stack = [(child, 1) for child in root]
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        if depth > 48 or count > 4096:
            raise ValueError("Too many SVG elements or nested groups")
        if node.tag not in SVG_ELEMENTS or (node.tag == "image" and "data-media" not in node.attrib):
            raise ValueError(f"Unsupported SVG element {node.tag}. Return shapes in a group.")
        if node.tag == "filter" and (set(node.attrib) != {"id"} or len(node) != 1 or node[0].tag != "feGaussianBlur"):
            raise ValueError("Only a single Gaussian blur is supported per filter")
        if node.tag == "feGaussianBlur" and (set(node.attrib) != {"stdDeviation"} or len(node)
                                             or not 0 <= float(node.get("stdDeviation")) <= 32):
            raise ValueError("Use a blur radius between 0 and 32")
        for key in node.attrib:
            if key.startswith(("{", "on")) or key.lower() in ("href", "src", "style"):
                raise ValueError(f"Use SVG presentation attributes instead of {key}")
        stack.extend((child, depth + 1) for child in node)
    return root


def selection_map(root, width, height):
    """Colour the validated tree in paint order. Keep native transforms, clips and masks."""
    colors = {}
    if not any("data-element" in node.attrib for node in root.iter()):
        return {}, None

    # Replacing a translucent vignette with solid black would hide the
    # entire illustration from hit testing, even where the gradient is clear.
    overlays = {f"url(#{node.get('id')})" for node in root.iter()
                if node.tag in ("linearGradient", "radialGradient") and node.get("id")
                and any(stop.get("stop-opacity", "1") != "1" for stop in node)}

    def paint(node, owner="", fill="black", stroke="none"):
        if node.tag in {"defs", "clipPath", "mask", "linearGradient", "radialGradient", "pattern"}:
            return
        owner = node.get("data-element", owner)
        node.attrib.pop("filter", None)
        if owner and owner not in colors:
            if len(owner) > 128:
                raise ValueError("Use element IDs of up to 128 characters")
            colors[owner] = ((len(colors) + 1) * 0x9e3779) & 0xffffff
        fill, stroke = node.get("fill", fill), node.get("stroke", stroke)
        if node.get("opacity") in ("0", "0.0") or node.get("visibility") == "hidden":
            return
        if owner or node.tag == "g":
            node.attrib.pop("opacity", None)
        if node.tag in {"g", "svg"}:
            for child in node:
                paint(child, owner, fill, stroke)
            return
        if node.tag in {"title", "desc"}:
            return
        if node.tag == "image":
            node.tag = "rect"
            node.attrib.pop("href", None)
        # Unmarked layers shield objects behind them, except decorative translucent overlays.
        if not owner and node.get("opacity", "1") != "1":
            node.set("opacity", "0")
            return
        color = f"#{colors.get(owner, 0):06x}"
        for key, value in (("fill", fill), ("stroke", stroke)):
            if not owner and value in overlays:
                node.set(key, "none")
            elif value not in ("none", "transparent"):
                node.set(key, color)
        for child in node:
            paint(child, owner, fill, stroke)

    paint(root)
    scale = min(1, 960 / max(width, height))
    png = resvg_py.svg_to_bytes(svg_string=ET.tostring(root, encoding="unicode"),
                               zoom=scale, font_family="sans-serif", font_files=FONT_FILES,
                               shape_rendering="crisp_edges")
    return colors, png


def validate_files(files):
    if not isinstance(files, dict) or "Scene.jsx" not in files or len(files) > 100:
        raise ValueError("Expected Scene.jsx and up to 100 files")
    total = 0
    for name, source in files.items():
        if not isinstance(source, str) or not name.endswith((".js", ".jsx", ".json")):
            raise ValueError("Only JSX, JS and JSON sources are supported")
        size = len(source.encode("utf-8"))
        total += size
        if size > (4 * 1024 * 1024 if name.endswith(".json") else 128 * 1024) or total > 6 * 1024 * 1024:
            raise ValueError("Limit code to 128 KiB per file, JSON to 4 MiB per file and scenes to 6 MiB")


def snapshot(folder):
    files = {}
    size = 0
    def visit(directory, depth):
        nonlocal size
        if depth > 8:
            raise ValueError("Too many nested folders")
        for path in directory.iterdir():
            if path.is_symlink() or path.name.startswith(".") or path.name == "node_modules":
                continue
            if path.is_dir():
                visit(path, depth + 1)
            elif path.suffix in {".js", ".jsx", ".json"} and path.is_file():
                size += path.stat().st_size
                if size > 6 * 1024 * 1024 or len(files) >= 100:
                    raise ValueError("Limit each scene to 100 files and 6 MiB total")
                files[path.relative_to(folder).as_posix()] = path.read_text(encoding="utf-8-sig")
    visit(folder, 0)
    validate_files(files)
    return files


def compile_project(vm, files):
    vm.eval((ROOT / "assets/compiler.js").read_text(encoding="utf-8"))
    transform = vm.get("compileScene")
    modules = []
    for name, text in files.items():
        if name.startswith("media/") and name.endswith(".json"):
            continue
        try:
            if name.endswith(".json"):
                json.loads(text)
                js = "exports.__esModule=true;exports.default=JSON.parse(" + json.dumps(text) + ");"
            else:
                js = transform(text)
            modules.append(f"[{json.dumps(name)}]: function(exports, require) {{\n{js}\n}}")
        except (ValueError, quickjs.JSException) as error:
            raise ValueError(f"{name} / {error}") from error
    runtime = (ROOT / "assets/runtime.js").read_text(encoding="utf-8")
    # Only use bytecode compiled here, in memory, by this exact QuickJS build.
    return vm.compile('"use strict";\n' + runtime + '\nrenderProject({' + ','.join(modules) + '}, props)')


class Scene:
    def __init__(self, files, width, height, fps, ffmpeg="ffmpeg", proxy=False, bin_assets=None):
        validate_files(files)
        self.files = dict(files)
        self.width, self.height = width, height
        self.proxy = proxy
        self.fps = Fraction(str(fps)).limit_denominator(100_000)
        seconds = json.loads(files.get("motion.json", "{}")).get("seconds", 4)
        if not (0 < width <= 4096 and 0 < height <= 4096 and width * height <= 4096 * 2160):
            raise ValueError("Use a project resolution up to 4096 x 2160 or portrait equivalent")
        if type(seconds) not in (float, int) or not 0 < seconds <= MAX_SECONDS:
            raise ValueError(f"Duration must be greater than 0 and at most {MAX_SECONDS} seconds.")
        if not 0 < self.fps <= 120:
            raise ValueError("Use a frame rate greater than 0 and at most 120 fps")
        frames = self.frames = max(1, math.floor(self.fps * seconds + 0.5))
        self.media = Media(self.files, ffmpeg, bin_assets)
        self.props = json.dumps(dict(width=width, height=height, frames=frames, fps=float(self.fps)))
        self.program = compile_project(context(), files)

    def close(self):
        self.media.close()

    def png(self, frame, pick_path=None):
        if not 0 <= frame < self.frames:
            raise ValueError(f"Frame must be between 0 and {self.frames - 1}")
        vm = context()
        props = vm.parse_json(self.props)
        vm.set("props", props)
        vm.set("currentFrame", frame)
        vm.eval("props.frame = currentFrame")
        try:
            fragment = vm.eval_bytecode(self.program)
            root = checked_svg(fragment, self.width, self.height)
            self.media.resolve(root)
            image = resvg_py.svg_to_bytes(svg_string=ET.tostring(root, encoding="unicode"),
                                          zoom=min(1, 720 / max(self.width, self.height)) if self.proxy else 1,
                                          font_family="sans-serif", font_files=FONT_FILES)
            if pick_path is not None:
                colors, pick = selection_map(root, self.width, self.height)
                if pick:
                    pick_path.write_bytes(pick)
                print("elements:" + json.dumps(colors, ensure_ascii=True), flush=True)
            return image
        except (ValueError, ET.ParseError, quickjs.JSException) as error:
            raise ValueError(f"Frame {frame}, {error}") from error


def init_worker(files, width, height, fps, ffmpeg, proxy, bin_assets):
    # Compile locally. QuickJS bytecode never comes from a project or another process.
    global _worker_scene
    _worker_scene = Scene(files, width, height, fps, ffmpeg, proxy, bin_assets)
    from multiprocessing.util import Finalize
    Finalize(None, _worker_scene.close, exitpriority=10)


def worker_frame(frame):
    return _worker_scene.png(frame)


def ordered_frames(scene, jobs, batches):
    if jobs == 1 or scene.frames < 12:
        for batch in batches:
            for frame in batch:
                yield scene.png(frame)
        return
    init = (scene.files, scene.width, scene.height, str(scene.fps), scene.media.ffmpeg, scene.proxy, scene.media.bin_assets)
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker, initargs=init) as workers:
        # Limit outstanding frames, including completed PNGs waiting for a slower predecessor.
        for batch in batches:
            pending = deque()
            for frame in batch:
                pending.append(workers.submit(worker_frame, frame))
                if len(pending) >= jobs * 2:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()


def playback(scene, start, jobs, requests, output):
    """Keep the worker pool alive, rendering only ranges the monitor requests."""
    if not 0 <= start < scene.frames:
        raise ValueError(f"Frame must be between 0 and {scene.frames - 1}")

    def batches():
        first = start
        while first < scene.frames:
            request = requests.read(1)
            if not request:
                return
            count = request[0]
            if not 1 <= count <= 16:
                raise ValueError("Request 1 to 16 preview frames")
            end = min(first + count, scene.frames)
            yield range(first, end)
            first = end

    for frame, png in enumerate(ordered_frames(scene, jobs, batches()), start):
        output.write(struct.pack(">II", frame, len(png)))
        output.write(png)
        output.flush()


def contact_sheet(scene, frames):
    """Render only the selected frames, preserving their absolute timing and order."""
    if not frames:
        last = scene.frames - 1
        sample = {round(last * position) for position in (.1, .5, .9)}
        preview = json.loads(scene.files.get("motion.json", "{}")).get("preview")
        if type(preview) in (int, float) and 0 < preview <= MAX_SECONDS:
            sample.add(min(last, math.floor(preview * scene.fps + .5)))
        frames = sorted(sample)
    if len(frames) > 9 or any(not 0 <= n < scene.frames for n in frames):
        raise ValueError(f"Choose up to nine frames between 0 and {scene.frames - 1}")
    columns = min(len(frames), 2 if len(frames) == 4 else 3)
    scale = min(420 / scene.width, 360 / scene.height)
    w, h = max(1, round(scene.width * scale)), max(1, round(scene.height * scale))
    cell = max(204, w) + 12
    width = columns * cell
    height = math.ceil(len(frames) / columns) * (h + 38)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="#181a1f"/>',
           '<defs><pattern id="grid" width="16" height="16" patternUnits="userSpaceOnUse">'
           '<rect width="16" height="16" fill="#484b50"/><path fill="#62656b" d="M0 0h8v8H0zM8 8h8v8H8z"/>'
           '</pattern></defs>']
    for i, frame in enumerate(frames):
        x = i % columns * cell + (cell - w) // 2
        y = i // columns * (h + 38) + 6
        png = base64.b64encode(scene.png(frame)).decode("ascii")
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="url(#grid)"/>')
        svg.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="data:image/png;base64,{png}"/>')
        svg.append(f'<text x="{x+w/2}" y="{y+h+22}" fill="white" text-anchor="middle" font-size="16">'
                   f'#{frame}   {float(frame / scene.fps):.3f} s</text>')
    svg.append("</svg>")
    image = resvg_py.svg_to_bytes(svg_string="".join(svg), font_family="sans-serif", font_files=FONT_FILES)
    print("frames:" + json.dumps(frames), flush=True)
    return image


def video(scene, ffmpeg, destination, jobs=1):
    # Stream lossless frames, including alpha, without a directory of PNGs.
    args = [ffmpeg, "-v", "error", "-nostdin", "-y", "-f", "image2pipe",
            "-framerate", str(scene.fps), "-c:v", "png", "-i", "pipe:0",
            "-an", "-c:v", "qtrle", "-pix_fmt", "argb", str(destination)]
    with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as proc:
        try:
            last = 0
            with proc.stdin:
                for frame, png in enumerate(ordered_frames(scene, jobs, [range(scene.frames)])):
                    proc.stdin.write(png)
                    progress = (frame + 1) * 99 // scene.frames
                    if progress > last:
                        print(f"progress:{progress}", flush=True)
                        last = progress
            proc.wait(timeout=60)
        except BrokenPipeError:
            proc.wait(timeout=10)
        except BaseException:
            proc.kill()
            raise
        if proc.returncode:
            log.seek(0)
            raise RuntimeError("FFmpeg failed. " + log.read(800).decode(errors="replace"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", default="30")
    parser.add_argument("--proxy", action="store_true", help="Scale preview pixels, retaining project coordinates")
    parser.add_argument("--pick", action="store_true", help="Write a preview selection map next to the PNG")
    still = parser.add_mutually_exclusive_group()
    still.add_argument("--frame", type=int, help="Render one PNG instead of a MOV")
    still.add_argument("--frames", nargs="*", type=int, help="Render a labeled PNG grid of up to nine frames")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path)
    destination.add_argument("--playback-from", type=int, help="Stream requested preview fragments from this frame")
    parser.add_argument("--bin-assets", action="store_true", help="Read a separate trusted editor asset map before the source line")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=min(4, max(1, (os.cpu_count() or 2) // 2)))
    args = parser.parse_args()
    stream = args.source == Path("-")
    if args.bin_assets and not stream:
        parser.error("Only the editor can supply bin assets on stdin")
    # Keep the host's paths separate from project files and the JavaScript VM.
    assets = json.loads(sys.stdin.buffer.readline()) if args.bin_assets else {}
    if args.playback_from is not None:
        if not stream or args.frame is not None or args.frames is not None or args.pick:
            parser.error("Playback requires a scene on stdin and no still-frame options")
        source = json.loads(sys.stdin.buffer.readline())
        with closing(Scene(source, args.width, args.height, args.fps, args.ffmpeg, proxy=True, bin_assets=assets)) as scene:
            playback(scene, args.playback_from, args.jobs, sys.stdin.buffer, sys.stdout.buffer)
        return
    source = json.load(sys.stdin.buffer) if stream else snapshot(args.source)
    suffix = ".png" if args.frame is not None or args.frames is not None else ".mov"
    if args.output.suffix.lower() != suffix or args.output.resolve() == args.source.resolve():
        raise ValueError(f"Expected a separate {suffix} output file")
    # Publish only complete results. Editors can keep reading the last good clip.
    with closing(Scene(source, args.width, args.height, args.fps, args.ffmpeg, args.proxy or args.frames is not None, assets)) as scene, \
            tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        result = Path(staging) / ("frame" + suffix)
        pick = None
        if args.frames is not None:
            result.write_bytes(contact_sheet(scene, args.frames))
        elif args.frame is None:
            video(scene, args.ffmpeg, result, args.jobs)
        else:
            pick = result.with_suffix(".pick.png") if args.pick else None
            result.write_bytes(scene.png(args.frame, pick))
        if not stream and snapshot(args.source) != source:
            raise ValueError("Scene changed during rendering. Render the latest version again.")
        if pick and pick.exists():
            pick.replace(args.output.with_suffix(".pick.png"))
        result.replace(args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(" ".join(str(error).split())[:600], file=sys.stderr)
        sys.exit(2)
