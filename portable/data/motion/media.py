# SPDX-License-Identifier: GPL-3.0-only
"""Resolve only embedded media. A scene cannot provide a URL or decoder arguments."""
import base64
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path


class Decoder:
    """A forward reader for a single constant-frame-rate H.264 clip."""

    def __init__(self, payload, fps, ffmpeg):
        if not isinstance(fps, (int, float)) or not 1 <= fps <= 120:
            raise ValueError("Invalid source fps")
        self.fps = fps
        self.ffmpeg = ffmpeg
        # Keep seekable media anonymous on Linux, even if a render is cancelled.
        self.memory = None
        self.options = {}
        if hasattr(os, "memfd_create") and Path("/proc/self/fd").is_dir():
            try:
                self.memory = os.fdopen(os.memfd_create("motion-video"), "w+b")
            except OSError:
                pass
        if self.memory is not None:
            self.memory.write(payload)
            self.memory.seek(0)
            fd = self.memory.fileno()
            self.path = Path(f"/proc/self/fd/{fd}")
            self.options["pass_fds"] = (fd,)
        else:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as clip:
                clip.write(payload)
                self.path = Path(clip.name)
        self.proc = None
        self.index = -1
        self.frame = None

    def stop(self):
        if self.proc:
            self.proc.kill()
            self.proc.stdout.close()
            self.proc.wait()
            self.proc = None

    def close(self):
        self.stop()
        if self.memory is not None:
            self.memory.close()
        else:
            self.path.unlink(missing_ok=True)

    def read(self, seconds):
        index = math.floor(seconds * self.fps + 1e-6)
        if self.index == index:
            return self.frame
        if not self.proc or index < self.index or index > self.index + 12:
            self.stop()
            self.proc = subprocess.Popen([
                self.ffmpeg, "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file",
                "-f", "mov", "-enable_drefs", "0", "-threads", "2", "-c:v", "h264",
                "-max_pixels", "8847360", "-ss", f"{index / self.fps:.8f}", "-i", str(self.path),
                "-map", "0:v:0", "-an", "-threads", "1", "-c:v", "png", "-pix_fmt", "rgb24",
                "-compression_level", "1", "-f", "image2pipe", "-"
            ], stdout=subprocess.PIPE, **self.options)
            self.index = index - 1
        while self.index < index:
            buf = self.proc.stdout
            png = bytearray(buf.read(8))
            if png != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Cannot decode video frame {index}. Check time and H.264 media.")
            while True:
                header = buf.read(8)
                size = int.from_bytes(header[:4], "big") + 4
                if len(header) != 8 or len(png) + size > 32 * 1024 * 1024:
                    raise ValueError("Invalid video frame")
                png.extend(header)
                png.extend(buf.read(size))
                if header[4:] == b"IEND":
                    break
            self.frame = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
            self.index += 1
        return self.frame


class Media:
    def __init__(self, files, ffmpeg):
        self.files = files
        self.ffmpeg = ffmpeg
        self.assets = {}

    def close(self):
        for asset in self.assets.values():
            if isinstance(asset, Decoder):
                asset.close()
        self.assets.clear()

    def load(self, name):
        if name not in self.files or not name.startswith("media/") or not name.endswith(".json"):
            raise ValueError(f"Missing embedded media {name}")
        if name not in self.assets:
            item = json.loads(self.files[name])
            if not isinstance(item, dict) or not isinstance(item.get("base64"), str):
                raise ValueError(f"Expected base64 media in {name}")
            data = item["base64"]
            raw = base64.b64decode(data, validate=True)
            kind = item.get("mime")
            if kind == "video/mp4" and raw[4:8] == b"ftyp":
                self.assets[name] = Decoder(raw, item.get("fps"), self.ffmpeg)
            elif ((kind == "image/png" and raw.startswith(b"\x89PNG\r\n\x1a\n"))
                  or (kind == "image/jpeg" and raw.startswith(b"\xff\xd8\xff"))):
                self.assets[name] = f"data:{kind};base64,{data}"
            else:
                raise ValueError("Use an embedded PNG, JPEG or H.264 MP4")
        return self.assets[name]

    def resolve(self, root):
        used = set()
        size = 0
        for node in root.iter("image"):
            name = node.attrib.pop("data-media")
            asset = self.load(name)
            time = node.attrib.pop("data-time", None)
            if isinstance(asset, Decoder):
                if time is None or not 0 <= float(time) <= 86400:
                    raise ValueError("Video time must be in seconds")
                used.add(name)
                if len(used) > 4:
                    raise ValueError("Use up to four simultaneous videos")
                uri = asset.read(float(time))
            else:
                uri = asset
            size += len(uri)
            if size > 48 * 1024 * 1024:
                raise ValueError("Too many embedded images in one frame")
            node.set("href", uri)
        for name, asset in list(self.assets.items()):
            if isinstance(asset, Decoder) and name not in used:
                asset.close()
                del self.assets[name]
