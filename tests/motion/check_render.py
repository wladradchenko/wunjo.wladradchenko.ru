# SPDX-License-Identifier: GPL-3.0-only
# /// script
# requires-python = ">=3.10"
# dependencies = ["quickjs-ng==0.18.0.2", "resvg-py==0.5.0"]
# ///
"""Run with uv run --script tests/motion/check_render.py and FFmpeg on PATH."""
import base64
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2] / "portable" / "data" / "motion"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))
from render import Scene, playback, snapshot, validate_files


def render(files, output, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "render.py"), "-", "--width", "320", "--height", "180",
         "--fps", "30000/1001", "--output", str(output), *args],
        input=json.dumps(files).encode(), capture_output=True, timeout=30)


def rgba(path, frame):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                                    f"select=eq(n\\,{frame})", "-frames:v", "1",
                                    "-pix_fmt", "rgba", "-f", "rawvideo", "-"])


def stream_preview(files, start, requests, jobs):
    return subprocess.run(
        [sys.executable, str(ROOT / "render.py"), "-", "--fps", "25", "--jobs", str(jobs),
         "--playback-from", str(start)],
        input=json.dumps(files).encode() + b"\n" + bytes(requests), capture_output=True, timeout=30)


class MotionTest(unittest.TestCase):
    def test_contact_sheet(self):
        files = {"motion.json": '{"seconds":4,"preview":3}', "Scene.jsx": """
            export default ({frame, width, height}) =>
                <rect width={width} height={height} fill={frame === 75 ? "red" : "blue"}/>
        """}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "sheet.png"
            result = render(files, output, "--fps", "25", "--frames")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"frames:[10, 50, 75, 89]", result.stdout)
            result = render(files, output, "--fps", "25", "--frames", "75", "0")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"frames:[75, 0]", result.stdout)
            width = int.from_bytes(output.read_bytes()[16:20], "big")
            pixels = rgba(output, 0)
            for pos, rgb in [(width//4, b"\xff\0\0"), (3*width//4, b"\0\0\xff")]:
                offset = (width * 50 + pos) * 4
                self.assertEqual(pixels[offset:offset+3], rgb)
            before = output.read_bytes()
            for batch in (["100"], ["-1"], ["0"] * 10):
                self.assertNotEqual(render(files, output, "--fps", "25", "--frames", *batch).returncode, 0)
                self.assertEqual(output.read_bytes(), before)

    def test_playback_delivers_before_next_request(self):
        # The UI requests the next fragment only after displaying the previous one.
        # Reading ahead before draining the worker queue would deadlock playback.
        files = snapshot(FIXTURES / "chart")
        output = io.BytesIO()
        with closing(Scene(files, 320, 180, 25, proxy=True)) as scene:
            def requests():
                for start, count in [(50, 3), (53, 1)]:
                    yield bytes([count])
                    expected = b""
                    for frame in range(start, start + count):
                        png = scene.png(frame)
                        expected += struct.pack(">II", frame, len(png)) + png
                    self.assertEqual(output.getvalue(), expected)
                    output.seek(0)
                    output.truncate()
                yield b""

            monitor = Mock()
            monitor.read.side_effect = requests()
            playback(scene, 50, 2, monitor, output)
            self.assertEqual(monitor.read.call_count, 3)

    def test_playback_fragments(self):
        files = {"motion.json": '{"seconds":3600}', "Scene.jsx": """
            export default function Scene({width, height, frame, frames}) {
                if (width !== 1920 || height !== 1080 || frames !== 90000 || frame < 89973)
                    throw Error('wrong time or coordinates')
                return <rect x={(frame-89973)*50} width={100} height={height} fill="red"/>
            }
        """}
        # The last request straddles the end. Closing input early must stop at a batch boundary.
        for jobs, requests, stop in [(1, [5], 89978), (2, [10, 10, 10], 90000)]:
            with self.subTest(jobs=jobs), closing(Scene(files, 1920, 1080, 25, proxy=True)) as scene:
                result = stream_preview(files, 89973, requests, jobs)
                self.assertEqual(result.returncode, 0, result.stderr)
                offset = 0
                for expected in range(89973, stop):
                    frame, size = struct.unpack_from(">II", result.stdout, offset)
                    offset += 8
                    self.assertEqual(frame, expected)
                    self.assertEqual(result.stdout[offset:offset + size], scene.png(expected))
                    offset += size
                self.assertEqual(offset, len(result.stdout))

    def test_playback_limits(self):
        files = snapshot(ROOT / "example")
        for start, count in [(-1, 1), (100, 1), (0, 0), (0, 17)]:
            with self.subTest(start=start, count=count):
                result = stream_preview(files, start, [count], 1)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)

    def test_blank_composition(self):
        files = snapshot(ROOT / "example")
        self.assertEqual(set(files), {"Scene.jsx", "motion.json"})
        with closing(Scene(files, 64, 36, 25)) as scene, tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(scene.frames, 100)
            for frame in (0, 99):
                output = Path(tmp) / "empty.png"
                output.write_bytes(scene.png(frame))
                self.assertFalse(any(rgba(output, 0)[3::4]))

    def test_long_scene_duration_and_seek(self):
        files = {"Scene.jsx": """export default function Scene({frame, frames}) {
            if (frame !== frames - 1 && frame !== 0) throw Error('unexpected frame')
            return <rect width="16" height="16" fill={frame ? "green" : "red"}/>
        }"""}
        for seconds, fps, frames in [(60.5, 30, 1815), (344, 30, 10320),
                                     (3600, "30000/1001", 107892), (3600, 120, 432000)]:
            files["motion.json"] = json.dumps({"seconds": seconds})
            with self.subTest(seconds=seconds, fps=fps), closing(Scene(files, 16, 16, fps)) as scene:
                self.assertEqual(scene.frames, frames)
                last = scene.png(frames - 1)
                self.assertNotEqual(last, scene.png(0))
                self.assertEqual(last, scene.png(frames - 1))
                with self.assertRaisesRegex(ValueError, "Frame must be"):
                    scene.png(frames)

        for seconds in (0, -1, 3600.001, True, None):
            files["motion.json"] = json.dumps({"seconds": seconds})
            with self.subTest(seconds=seconds), self.assertRaisesRegex(ValueError, "3600 seconds"):
                Scene(files, 16, 16, 30)

    def test_motion_guides(self):
        # The snippets shown to an agent should be runnable inside the same sandbox.
        for guide in (ROOT / "guidance/skills").glob("*.md"):
            with self.subTest(guide=guide.stem), tempfile.TemporaryDirectory() as tmp:
                self.assertFalse((ROOT.parent / "guidance/skills" / guide.name).exists())
                text = guide.read_text()
                self.assertIn(f"name: {guide.stem}\n", text)
                source = re.search(r"```jsx\n(.*?)```", text, re.S).group(1)
                files = {"Scene.jsx": source, "data.json": '{"ink":"white","headline":"Wunjo"}'}
                if "media/photo.json" in source:
                    with closing(Scene(snapshot(FIXTURES / "chart"), 160, 90, 25)) as photo:
                        files["media/photo.json"] = json.dumps({"mime": "image/png", "base64": base64.b64encode(photo.png(15)).decode()})
                with closing(Scene(files, 320, 180, 25)) as scene:
                    path = Path(tmp) / "example.png"
                    path.write_bytes(scene.png(25))
                    self.assertTrue(any(rgba(path, 0)[3::4]))

    def test_proxy_keeps_design_coordinates(self):
        files = {"Scene.jsx": """export default function Scene({width, height}) {
            if (width !== 1920 || height !== 1080) throw Error('changed design')
            return <rect width={width} height={height} fill="red"/>
        }"""}
        with closing(Scene(files, 1920, 1080, 25, proxy=True)) as scene:
            png = scene.png(0)
            self.assertEqual(int.from_bytes(png[16:20], "big"), 720)
            self.assertEqual(int.from_bytes(png[20:24], "big"), 405)

    def test_fixtures_outside_runtime(self):
        for scene in FIXTURES.glob("*/Scene.jsx"):
            self.assertFalse((ROOT / scene.parent.name).exists(), scene.parent.name)

    def test_gradient_overlay(self):
        files = {"Scene.jsx": """
            export default function Scene() {
              return <>
                <defs>
                  <linearGradient id="shade" x1="0%" y1="0%" x2="0%" y2="100%">
                    <stop offset="40%" stopColor="black" stopOpacity="0"/>
                    <stop offset="100%" stopColor="black" stopOpacity=".75"/>
                  </linearGradient>
                </defs>
                <rect width="32" height="100" fill="white"/>
                <rect width="32" height="100" fill="url(#shade)"/>
              </>
            }
        """}
        with tempfile.TemporaryDirectory() as tmp, closing(Scene(files, 32, 100, 25)) as scene:
            output = Path(tmp) / "shade.png"
            output.write_bytes(scene.png(0))
            pixels = rgba(output, 0)
            for row, expected in [(20, 255), (70, 158), (99, 65)]:
                offset = 4 * (row * 32 + 16)
                self.assertAlmostEqual(pixels[offset], expected, delta=3)
                self.assertEqual(pixels[offset + 3], 255)

    def test_collection(self):
        for preset in ("build", "commit", "publish", "design", "prompt", "lesson", "planet", "speedart"):
            with self.subTest(preset=preset), tempfile.TemporaryDirectory() as tmp:
                files = snapshot(FIXTURES / preset)
                settings = json.loads(files["motion.json"])
                controls = json.loads(files["controls.json"])
                data = json.loads(files["data.json"])
                for control in controls.values():
                    self.assertTrue(all(key in data for key in control["fields"]))
                frame = round(settings["preview"] * 25)
                w, h = (180, 320) if preset in ("planet", "speedart") else (320, 180)
                preview = Path(tmp) / "cover.png"
                result = render(files, preview, "--frame", str(frame), "--pick", "--fps", "25",
                                "--width", str(w), "--height", str(h))
                self.assertEqual(result.returncode, 0, result.stderr)
                colors = json.loads(result.stdout.decode().split("elements:")[1].splitlines()[0])
                pixels = rgba(preview.with_suffix(".pick.png"), 0)
                self.assertTrue(any(colors[key].to_bytes(3, "big") + b"\xff" in pixels
                                    for key in controls if key in colors))
                self.assertNotEqual(rgba(preview, 0), bytes(w*h*4))

    def test_project_bin_media(self):
        files = {"Scene.jsx": """
            import {Picture, Video} from 'wunjo'
            export default function Scene({frame, fps, width, height}) {
              return <>
                <Video src="asset://dancer" width={width} height={height} time={frame/fps}/>
                <Picture src="asset://logo" width="20" height="12"/>
              </>
            }
        """}
        with tempfile.TemporaryDirectory() as tmp:
            movie = Path(tmp) / "video with spaces.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=96x54:r=24",
                            "-frames:v", "12", "-c:v", "libx264", str(movie)], check=True)
            original = movie.read_bytes()
            photo = Path(tmp) / "фото.png"
            with closing(Scene(snapshot(FIXTURES / "chart"), 160, 90, 25)) as chart:
                photo.write_bytes(chart.png(15))
            # A bin duration rounded up by one frame must still hold the last picture.
            links = {"asset://dancer": dict(kind="video", path=str(movie), fps=24, seconds=.54),
                     "asset://logo": dict(kind="image", path=str(photo))}
            with closing(Scene(files, 96, 54, 24, bin_assets=links)) as scene:
                last = scene.png(90)
                self.assertNotEqual(scene.png(0), last)
                self.assertEqual(scene.png(11), last)
            trimmed = {"Scene.jsx": """
                import {Sequence, Video} from 'wunjo'
                export default function Scene({frame,fps,width,height}) {
                  return <Sequence frame={frame} start={2} duration={4}>
                    {local => <Video src="asset://dancer" time={(8+local)/fps} width={width} height={height}/>}
                  </Sequence>
                }
            """}
            with closing(Scene(trimmed, 96, 54, 24, bin_assets=links)) as scene:
                self.assertNotEqual(scene.png(1), scene.png(2))
                self.assertNotEqual(scene.png(5), scene.png(6))
                self.assertEqual(scene.png(1), scene.png(6))
            output = Path(tmp) / "preview.png"
            result = subprocess.run(
                [sys.executable, str(ROOT / "render.py"), "-", "--bin-assets", "--width", "96", "--height", "54",
                 "--fps", "24", "--output", str(output), "--frame", "11", "--pick"],
                input=(json.dumps(links) + "\n" + json.dumps(files)).encode(), capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_bytes(), last)
            self.assertIn(b'"dancer"', result.stdout)
            self.assertIn(b'"logo"', result.stdout)
            self.assertEqual(movie.read_bytes(), original)
            self.assertTrue(photo.exists())
            # A scene cannot manufacture a host link by supplying a JSON source.
            files["links.json"] = json.dumps(links)
            with closing(Scene(files, 96, 54, 24)) as scene, self.assertRaisesRegex(ValueError, "Missing asset://dancer"):
                scene.png(0)

    def test_video_seek_and_blur(self):
        files = snapshot(FIXTURES / "lesson")
        with closing(Scene(files, 320, 180, 25)) as scene:
            scene.png(170)
            forward = scene.png(178)
            scene.png(681)
            self.assertEqual(forward, scene.png(178))
        with closing(Scene(snapshot(FIXTURES / "design"), 320, 170, 25)) as scene:
            self.assertNotEqual(scene.png(260), scene.png(361))

    def test_draw(self):
        files = snapshot(FIXTURES / "draw")
        scene = Scene(files, 320, 170, 60)
        self.assertEqual(scene.frames, 960)
        fox = scene.png(660)
        self.assertNotEqual(fox, scene.png(54))
        self.assertEqual(fox, Scene(files, 320, 170, 30).png(330))
        self.assertEqual(fox, scene.png(660))
        with tempfile.TemporaryDirectory() as tmp:
            # Exercise the editor's stdin protocol, including the large illustration.
            output = Path(tmp) / "draw.png"
            def fox_left():
                result = render(files, output, "--frame", "660", "--fps", "60", "--height", "170", "--pick")
                self.assertEqual(result.returncode, 0, result.stderr)
                colors = json.loads(result.stdout.decode().split("elements:")[1].splitlines()[0])
                self.assertTrue({"sky", "sun", "fox", "steps"} <= colors.keys())
                pixels = rgba(output.with_suffix(".pick.png"), 0)
                fox_pixel = colors["fox"].to_bytes(3, "big") + b"\xff"
                return min(i // 4 % 320 for i in range(0, len(pixels), 4) if pixels[i:i+4] == fox_pixel)
            before = fox_left()
            self.assertEqual(output.read_bytes(), fox)
            data = json.loads(files["data.json"])
            data["foxX"] -= 200
            files["data.json"] = json.dumps(data)
            self.assertLess(fox_left(), before - 15)
            self.assertNotEqual(output.read_bytes(), fox)
        for name, size in [("Scene.jsx", 128 * 1024), ("large.json", 4 * 1024 * 1024)]:
            with self.assertRaisesRegex(ValueError, "Limit code"):
                validate_files({"Scene.jsx": "", name: "x" * (size + 1)})

    def test_graphics_and_picking(self):
        files = {"Scene.jsx": """
            import {Canvas, Group, Text, Path, Sequence, spring, bezier} from 'wunjo'
            export default function Scene({frame, width, height}) {
              const s = spring(30, 30, {damping:20})
              if (Math.abs(s-(1-11*Math.exp(-10))) > 1e-7 ||
                  Math.abs(bezier(.2,0,.8,1)(.5)-.5) > .00001) throw Error('timing')
              return <Canvas width={width} height={height}>
                <defs><clipPath id="cut"><rect width="30" height="40"/></clipPath></defs>
                <Group id="base" x={30} y={25}>
                  <rect width="90" height="80"/>
                  <Sequence frame={frame} start={2} duration={3}>{n =>
                    <Group id="top" x={n*10} clipPath="url(#cut)">
                      <rect width="90" height="40" fill="red"/>
                    </Group>}</Sequence>
                  <Group id="hidden" opacity={0}><rect width="90" height="80"/></Group>
                </Group>
                <Path id="stroke" d="M140 30h80" stroke="blue" strokeWidth={6} draw={.5} length={80}/>
                <Text id="title" text="Hello" x={10} y={145} size={22}/>
              </Canvas>
            }
        """}
        with tempfile.TemporaryDirectory() as tmp:
            preview = Path(tmp) / "preview.png"
            result = render(files, preview, "--frame", "4", "--pick")
            self.assertEqual(result.returncode, 0, result.stderr)
            colors = json.loads(result.stdout.decode().split("elements:")[1].splitlines()[0])
            pixels = rgba(preview.with_suffix(".pick.png"), 0)
            def at(x, y):
                pos = (y * 320 + x) * 4
                return int.from_bytes(pixels[pos:pos+3], "big")
            self.assertEqual(at(45, 35), colors["base"])
            self.assertEqual(at(55, 35), colors["top"])
            self.assertEqual(at(85, 35), colors["base"])
            self.assertEqual(at(160, 30), colors["stroke"])
            self.assertEqual(at(200, 30), 0)
            self.assertEqual(preview.read_bytes(), Scene(files, 320, 180, "30000/1001").png(4))

    def test_parallel(self):
        files = {"Scene.jsx": "export default ({frame}) => <rect x={frame*10} width='8' height='8'/>",
                 "motion.json": '{"seconds":0.5}'}
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "parallel.mov"
            result = render(files, clip, "--jobs", "2")
            self.assertEqual(result.returncode, 0, result.stderr)
            for frame in (2, 14):
                pixels = rgba(clip, frame)
                self.assertEqual(pixels[(frame * 10 + 2) * 4 + 3], 255)

    def test_project(self):
        files = snapshot(FIXTURES / "chart")
        scene = Scene(files, 320, 180, 30)
        last = scene.png(119)
        self.assertNotEqual(last, scene.png(12))
        self.assertEqual(last, scene.png(119))
        files["data.json"] = json.dumps(dict(title="Прибыль", values=[1, 2, 3], accent="#ffc321"))
        self.assertNotEqual(last, Scene(files, 320, 180, 30).png(119))

    def test_video_and_preview(self):
        files = {
            "Scene.jsx": """
                import React from 'react'
                import Dot from './components/Dot'
                export default ({frame}) => <Dot x={frame + 15} />
            """,
            "components/Dot.jsx": """
                import color from '../color.json'
                export default ({x}) => <circle cx={x} cy={15} r={10} fill={color.fill}/>
            """,
            "color.json": '{"fill":"#ff0000"}',
            "motion.json": '{"seconds":0.2}',
        }
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "test.mov"
            preview = Path(tmp) / "preview.png"
            for result in (render(files, clip), render(files, preview, "--frame", "4")):
                self.assertEqual(result.returncode, 0, result.stderr)
            meta = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-of", "json",
                                                       "-show_streams", str(clip)]))["streams"][0]
            self.assertEqual(meta["nb_frames"], "6")
            self.assertEqual(meta["avg_frame_rate"], "30000/1001")
            pixels = rgba(clip, 4)
            self.assertEqual(pixels, rgba(preview, 0))
            self.assertEqual(pixels[3], 0)
            self.assertEqual(pixels[(15 * 320 + 19) * 4 + 3], 255)
            before = clip.read_bytes()
            files["Scene.jsx"] = 'export default () => <g>'
            self.assertNotEqual(render(files, clip).returncode, 0)
            self.assertEqual(clip.read_bytes(), before)

    def test_rejected_scenes(self):
        for code, reason in [
            ("import x from '../other'; export default () => <g>{x}</g>", "outside scene"),
            ("export default () => <image href='file:///image.png'/>", "Unsupported SVG"),
            ("export default () => <image data-media='x' href='file:///bad'/>", "presentation attributes"),
            ("export default () => <image data-media='/tmp/bad'/>", "Missing embedded media"),
            ("export default () => <filter id='a'><feGaussianBlur stdDeviation='800'/></filter>", "blur radius"),
            ("export default () => <script/>", "Unsupported SVG"),
            ("export default () => {while (true) {}}", "interrupted"),
        ]:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    Scene({"Scene.jsx": code}, 320, 180, 30).png(0)


if __name__ == "__main__":
    unittest.main()
