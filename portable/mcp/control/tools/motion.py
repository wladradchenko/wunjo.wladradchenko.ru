# SPDX-License-Identifier: GPL-3.0-only
"""Motion projects use the same workspace as the QML editor, even with no window open."""
from __future__ import annotations

import json
import time
from mcp.server.fastmcp import Context, Image
from mcp.types import ToolAnnotations

from control.tools.preview import _seen


def register(mcp, helpers):
    def request(ctx, action, **params):
        app = helpers.get_resolve(ctx)._app
        payload = json.dumps(dict(action=action, **params), ensure_ascii=False)
        raw = app._call("scriptMotion", payload)
        return json.loads(raw) if isinstance(raw, str) else raw

    def send(ctx, action, **params):
        try:
            reply = request(ctx, action, **params)
            if reply.get("error"):
                return "ERROR: " + reply["error"]
            return json.dumps(reply, ensure_ascii=False)
        except Exception as error:
            return f"ERROR: {error}"

    @mcp.tool()
    def motion_skills(ctx: Context, name: str = "") -> str:
        """Only for Wunjo Motion. List its React/SVG guides, or read one by name.
        Start with motion-graphics before creating or editing a composition.
        """
        return send(ctx, "skills", name=name)

    @mcp.tool()
    def motion_scenes(ctx: Context, scene_id: str = "") -> str:
        """List project fps, size and all Motion compositions (scene_id, name, seconds, frame_count, preview_frame, bin_ids).
        Pass a full scene_id to list its virtual files. Names can repeat. Inspect candidates with motion_frames.
        """
        return send(ctx, "files", scene_id=scene_id) if scene_id else send(ctx, "list")

    @mcp.tool()
    def motion_create(ctx: Context, name: str) -> str:
        """Create a blank transparent composition. Returns scene_id and virtual files (Scene.jsx and motion.json).
        Wunjo provides the runtime. No shell setup or package installation is needed.
        """
        return send(ctx, "create", name=name)

    @mcp.tool()
    def motion_duplicate(ctx: Context, scene_id: str, name: str = "") -> str:
        """Copy saved virtual files to an independent scene_id. Omit name to keep the original name.
        The copy has no rendered clip or timeline instances. Use its new ID for subsequent edits.
        """
        return send(ctx, "duplicate", scene_id=scene_id, name=name)

    @mcp.tool(annotations=ToolAnnotations(destructiveHint=True, readOnlyHint=False))
    def motion_delete(ctx: Context, scene_id: str) -> str:
        """Delete the specified Motion composition and its sources only on explicit user request.
        Fails for linked bin clips, an open unsaved draft or a running render. Never removes clips.
        """
        return send(ctx, "remove", scene_id=scene_id)

    @mcp.tool()
    def motion_assets(ctx: Context, scene_id: str, include_bin: bool = False) -> str:
        """List Motion media links and missing sources. Set include_bin for eligible Project Bin clips and bin_id values.
        Returns metadata only. Read motion_skills("motion-media") before using media.
        """
        return send(ctx, "assets", scene_id=scene_id, include_bin=include_bin)

    @mcp.tool()
    def motion_attach_asset(ctx: Context, scene_id: str, bin_id: str, alias: str = "") -> str:
        """Link a Project Bin image or video to a scene. An optional alias such as dancer must be unique.
        Use the returned asset:// source in Picture or Video via motion_write. Does not edit JSX.
        """
        return send(ctx, "attach_asset", scene_id=scene_id, bin_id=bin_id, alias=alias)

    @mcp.tool()
    def motion_replace_asset(ctx: Context, scene_id: str, alias: str, bin_id: str, expected_uuid: str) -> str:
        """Relink one alias to a new clip of the same kind. Pass the old link's uuid from motion_assets.
        Preserves the JSX, animation and original Project Bin clip. Preview the result before rendering.
        """
        return send(ctx, "replace_asset", scene_id=scene_id, alias=alias, bin_id=bin_id, expected_uuid=expected_uuid)

    @mcp.tool()
    def motion_read(ctx: Context, scene_id: str, file: str = "Scene.jsx") -> str:
        """Read a scene file and the revision needed to change it."""
        return send(ctx, "read", scene_id=scene_id, file=file)

    @mcp.tool()
    def motion_write(ctx: Context, scene_id: str, file: str, source: str, revision: str = "") -> str:
        """Send UTF-8 source text directly to a virtual project file. Pass the revision from motion_read for every existing file.
        Use a relative path like components/Title.jsx. Omit revision for a new file.
        Scene.jsx exports a default React component returning SVG children.
        """
        return send(ctx, "write", scene_id=scene_id, file=file, source=source, revision=revision)

    def inspect(ctx, scene_id, action, inline_image, **params):
        try:
            job = request(ctx, action, scene_id=scene_id, inspect=True, **params)
            token = job.get("id")
            deadline = time.monotonic() + 30
            while job.get("state") == "running" and time.monotonic() < deadline:
                time.sleep(0.2)
                job = request(ctx, "status")
                if job.get("id") != token:
                    return "ERROR: Preview superseded or project changed"
            if job.get("error"):
                return "ERROR: " + job["error"]
            if job.get("state") == "done":
                if job.get("scene_id") != scene_id:
                    return "ERROR: Preview belongs to another scene"
                return Image(path=job["path"]) if inline_image else _seen(job["path"])
            return "Preview still running. Check motion_status."
        except Exception as error:
            return f"ERROR: {error}"

    @mcp.tool()
    def motion_preview(ctx: Context, scene_id: str, frame: int = 0, inline_image: bool = False):
        """Inspect one zero-based frame. Use motion_status for selectable elements.
        Set inline_image to receive image content even when the client normally gets file paths.
        """
        return inspect(ctx, scene_id, "preview", inline_image, frame=frame)

    @mcp.tool()
    def motion_frames(ctx: Context, scene_id: str, frames: list[int] | None = None, inline_image: bool = False):
        """See a labeled contact sheet of one Motion composition, including unrendered edits saved in the project.
        Omit frames for early, middle, late and configured preview samples, or supply up to nine zero-based frames.
        Set inline_image to receive the image instead of a path. Does not create a clip or touch the timeline.
        """
        if frames is not None and (not 1 <= len(frames) <= 9 or min(frames) < 0):
            return "ERROR: Supply one to nine nonnegative frame numbers or omit frames."
        return inspect(ctx, scene_id, "frames", inline_image, frames=frames or [])

    @mcp.tool()
    def motion_render(ctx: Context, scene_id: str, add_to_timeline: bool = True, position: int = -1) -> str:
        """Finish a Motion composition in the editor. Renders a silent transparent MOV into the bin.
        Places it once above the footage at the playhead (-1) or a timeline frame (0 for an intro).
        Existing instances update in place. Set add_to_timeline=false to skip new placement.
        For preview only use motion_frames. Poll motion_status for timeline or timeline_error.
        """
        if position < -1:
            return "ERROR: Use -1 for the playhead or a nonnegative timeline frame."
        return send(ctx, "render", scene_id=scene_id, add_to_timeline=add_to_timeline, position=position)

    @mcp.tool()
    def motion_status(ctx: Context) -> str:
        """Latest job id, state, progress and result. Previews include visible element IDs with normalized x, y, width and height."""
        return send(ctx, "status")
