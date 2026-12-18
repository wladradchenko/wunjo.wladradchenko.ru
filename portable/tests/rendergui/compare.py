# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
"""Check both render paths with a reference renderer and a candidate built for the same MLT."""
import argparse
import os
import struct
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET


DATA = Path(__file__).resolve().parent
TITLES = DATA.parents[1] / "data/titles"
SHADOWS = [(0, 0, 0), (1, 8, 8), (6, 14, 18), (8, -20, 5), (12.3, 6.4, -8.2),
           (0, 5, 8), ("0=1;4=12", -3, 15)]


def scenes():
    for title in sorted(TITLES.glob("*.kdenlivetitle")):
        yield title.stem, dict(mlt_service="kdenlivetitle", resource=title), {}
    yield "rich", dict(mlt_service="kdenlivetitle", resource=DATA / "rich.kdenlivetitle"), {}
    card = dict(mlt_service="qimage", resource=DATA / "card.svg")
    yield "svg", card, {}
    yield "glax", dict(mlt_service="glaxnimate", resource=DATA / "scene.json"), {}
    yield "qtext", dict(mlt_service="qtext", resource="title", text="Timeline 14"), {}
    for index, (radius, x, y) in enumerate(SHADOWS):
        yield f"shadow{index}", card, dict(mlt_service="dropshadow", color="#ed1267ef", radius=radius, x=x, y=y)


def add_properties(parent, properties):
    for name, value in properties.items():
        ET.SubElement(parent, "property", name=name).text = str(value)


def playlist(path, producer, effect, output, frames):
    span = {"in": "0", "out": str(frames - 1)}
    root = ET.Element("mlt")
    profile = dict(line.split("=", 1) for line in (DATA / "profile").read_text().splitlines())
    ET.SubElement(root, "profile", profile)
    if output:
        ET.SubElement(root, "consumer", span, mlt_service="avformat", target=str(output),
                      vcodec="ffv1", threads="1", pix_fmt="bgra", an="1", real_time="-1")
    clip = ET.SubElement(root, "producer", span, id="p")
    add_properties(clip, producer)
    if effect:
        add_properties(ET.SubElement(clip, "filter", span), effect)
    ET.SubElement(ET.SubElement(root, "playlist"), "entry", span, producer="p")
    ET.ElementTree(root).write(path, encoding="utf-8")


def verify_rich_text(output):
    # The fallback says Wunjo in white. Both builds may silently ignore the HTML.
    pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-i", output, "-frames:v", "1",
                                      "-pix_fmt", "rgba", "-f", "rawvideo", "-"], timeout=60)
    if not any(r > 180 and 40 < g < 145 and b < 70 and a > 180 for r, g, b, a in struct.iter_unpack("BBBB", pixels)):
        raise ValueError(f"Missing orange text in {output}")


def render(build, modules, melt, folder, require_rich_text=False):
    repository = folder / "modules"
    repository.mkdir(parents=True)
    # Each build contains its own wunjo_render and replacement MLT modules.
    for module in modules.glob("*.so"):
        replacement = build / module.name
        (repository / module.name).symlink_to(replacement if replacement.exists() else module)
    for name in ("libmltqt6.so", "libmltglaxnimate-qt6.so"):
        if not (build / name).is_file() or not (repository / name).is_file():
            raise FileNotFoundError(name)
    env = dict(os.environ, MLT_REPOSITORY=str(repository), QT_QPA_PLATFORM="offscreen", OMP_NUM_THREADS="2")
    for name, producer, effect in scenes():
        for mode in ("preview-chunks", "delivery"):
            directory = folder / name / mode
            directory.mkdir(parents=True)
            source = directory / "scene.mlt"
            output = directory / "0.mkv"
            preview = mode == "preview-chunks"
            count = 5 if preview else (125 if name == "simple-scroll" else 10)
            playlist(source, producer, effect, None if preview else output, max(10, count))
            args = [build / "wunjo_render", mode]
            if preview:
                args += [source, directory, "0", str(count - 1), DATA / "profile", "mkv",
                         "vcodec=ffv1 threads=1 pix_fmt=bgra an=1 real_time=-1"]
            else:
                args += [melt, source]
            subprocess.run(args, env=env, check=True, timeout=60)
            if require_rich_text and name == "rich":
                verify_rich_text(output)
            decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", output, "-f", "framemd5", "-"], timeout=60)
            frames = [line for line in decoded.splitlines() if not line.startswith(b"#")]
            if len(frames) != count:
                raise ValueError(f"Expected {count} frames for {name}/{mode}, got {len(frames)}")
            yield (name, mode), frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "modules", "melt"):
        parser.add_argument(arg, type=lambda p: Path(p).resolve())
    parser.add_argument("--require-rich-text", action="store_true", help="Require qt-html-v1 support in both MLT builds")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        baseline = dict(render(args.before, args.modules, args.melt, root / "before", args.require_rich_text))
        count = 0
        for key, frames in render(args.after, args.modules, args.melt, root / "after", args.require_rich_text):
            if frames != baseline.pop(key):
                raise ValueError(f"Different decoded frames for {key}")
            count += len(frames)
        if baseline:
            raise ValueError(f"Missing results for {list(baseline)}")
        print(f"{count} frames matched")


if __name__ == "__main__":
    main()
