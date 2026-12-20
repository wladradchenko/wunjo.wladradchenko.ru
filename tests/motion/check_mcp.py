# SPDX-License-Identifier: GPL-3.0-only
# /// script
# requires-python = ">=3.10"
# dependencies = ["mcp>=1,<2"]
# ///
"""Check FastMCP schemas and forwarding with a stand-in for the editor socket."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from mcp.server.fastmcp import FastMCP

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "portable/mcp"))
from control.tools import motion
from control import profiles
from unittest.mock import patch


FIRST = "29c467ef-a7e0-4475-ae50-2c57c75b9817"
SECOND = "1457693c-14e5-4790-9137-1ef793c09ff4"


class Editor:
    def _call(self, method, payload):
        assert method == "scriptMotion"
        request = json.loads(payload)
        if request["action"] == "skills":
            assert request["name"] == "motion-graphics"
            return json.dumps({"source": "React and SVG"})
        if request["action"] == "create":
            assert request == {"action": "create", "name": "Тест"}
            return json.dumps({"scene_id": SECOND, "name": "Тест", "files": ["Scene.jsx"]}, ensure_ascii=False)
        if request["action"] == "list":
            return json.dumps({"scenes": [{"name": "Тест", "scene_id": uid} for uid in (FIRST, SECOND)]}, ensure_ascii=False)
        if request["action"] == "duplicate":
            assert request == {"action": "duplicate", "scene_id": FIRST, "name": "Вариант"}
            return json.dumps({"scene_id": SECOND, "name": "Вариант"})
        if request["action"] != "status":
            assert request["scene_id"] == SECOND and "name" not in request
        if request["action"] == "assets":
            assert request["include_bin"]
            return '{"assets":[],"candidates":[{"bin_id":"7"}]}'
        if request["action"] in ("attach_asset", "replace_asset"):
            assert request["alias"] == "dancer" and request["bin_id"] == "7"
            if request["action"] == "replace_asset":
                assert request["expected_uuid"] == FIRST
            return '{"src":"asset://dancer"}'
        if request["action"] == "remove":
            return json.dumps({"removed": SECOND})
        if request["action"] == "frames":
            assert request["inspect"] and request["frames"] in ([], [1, 12, 24])
            return json.dumps({"state": "done", "scene_id": SECOND, "path": "sheet.png"})
        if request["action"] == "render":
            return json.dumps(request)
        if request["action"] in ("read", "files"):
            return json.dumps({"scene_id": SECOND})
        if request["action"] == "write":
            assert request["file"] == "components/Bar.jsx"
            assert request["revision"] == "old"
            return '{"error":"Revision conflict"}'
        if request["action"] == "preview":
            return '{"state":"running", "id":"1"}'
        assert request["action"] == "status"
        return '{"state":"failed","id":"1","error":"Invalid JSX"}'


async def check():
    mcp = FastMCP("motion-test")
    motion.register(mcp, SimpleNamespace(get_resolve=lambda ctx: SimpleNamespace(_app=Editor())))
    with patch.dict("os.environ", WUNJO_TOOL_PROFILE="core"):
        profiles.apply(mcp)
    tools = {item.name: item for item in await mcp.list_tools()}
    assert set(tools) == {"motion_" + action for action in (
        "skills", "scenes", "assets", "attach_asset", "replace_asset", "create", "duplicate", "delete", "frames", "read", "write", "preview", "render", "status")}
    assert tools["motion_delete"].annotations.destructiveHint
    assert set(tools["motion_create"].inputSchema["properties"]) == {"name"}
    assert "React and SVG" in str(await mcp.call_tool("motion_skills", dict(name="motion-graphics")))
    assert SECOND in str(await mcp.call_tool("motion_create", dict(name="Тест")))
    scenes = str(await mcp.call_tool("motion_scenes", {}))
    assert FIRST in scenes and SECOND in scenes
    assert SECOND in str(await mcp.call_tool("motion_duplicate", dict(scene_id=FIRST, name="Вариант")))
    assert "candidates" in str(await mcp.call_tool("motion_assets", dict(scene_id=SECOND, include_bin=True)))
    link = dict(scene_id=SECOND, alias="dancer", bin_id="7")
    assert "asset://dancer" in str(await mcp.call_tool("motion_attach_asset", link))
    assert "asset://dancer" in str(await mcp.call_tool("motion_replace_asset", dict(**link, expected_uuid=FIRST)))
    with patch.dict("os.environ", WUNJO_VISION="0"):
        assert "sheet.png" in str(await mcp.call_tool("motion_frames", dict(scene_id=SECOND)))
        assert "sheet.png" in str(await mcp.call_tool("motion_frames", dict(scene_id=SECOND, frames=[1, 12, 24])))
    for frames in ([-1], [], list(range(10))):
        assert "ERROR:" in str(await mcp.call_tool("motion_frames", dict(scene_id=SECOND, frames=frames)))
    for params, placement, frame in (({}, True, -1), ({"position": 0}, True, 0), ({"add_to_timeline": False}, False, -1)):
        result = await mcp.call_tool("motion_render", dict(scene_id=SECOND, **params))
        request = json.loads((result[0] if isinstance(result, tuple) else result)[0].text)
        assert request == dict(action="render", scene_id=SECOND, add_to_timeline=placement, position=frame)
    assert "ERROR:" in str(await mcp.call_tool("motion_render", dict(scene_id=SECOND, position=-2)))
    for action in ("scenes", "read"):
        assert SECOND in str(await mcp.call_tool("motion_" + action, dict(scene_id=SECOND)))
    write = await mcp.call_tool("motion_write", dict(scene_id=SECOND, file="components/Bar.jsx", revision="old", source="new"))
    assert "ERROR: Revision conflict" in str(write)
    preview = await mcp.call_tool("motion_preview", dict(scene_id=SECOND, frame=3))
    assert "ERROR: Invalid JSX" in str(preview)
    assert SECOND in str(await mcp.call_tool("motion_delete", dict(scene_id=SECOND)))
    print("All fourteen Motion tools available in core. Scene IDs, conflicts, frames and lifecycle OK.")


if __name__ == "__main__":
    asyncio.run(check())
