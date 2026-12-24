# SPDX-License-Identifier: GPL-3.0-only
"""Built-in 3D Scene. Project source and edits stay in the editor."""
import json
import time
from mcp.server.fastmcp import Context, Image
from control.tools.preview import _seen


def register(mcp, helpers):
    def request(ctx, action, **kwargs):
        payload = dict(action=action, **{k:v for k,v in kwargs.items() if v is not None})
        app = helpers.get_resolve(ctx)._app
        raw = app._call("scriptScene3D", json.dumps(payload, ensure_ascii=False))
        return json.loads(raw) if isinstance(raw, str) else raw

    def run(ctx, action, **kwargs):
        result = request(ctx, action, **kwargs)
        token = result.get("id")
        if action in ("create", "write", "duplicate", "board"):
            deadline = time.monotonic()+30
            while result.get("state") == "running" and time.monotonic()<deadline:
                time.sleep(.2)
                result = request(ctx,"status")
                if not token or result.get("id") != token:
                    raise ValueError("Job superseded or project changed")
        if result.get("error"):
            raise ValueError(result["error"])
        return result

    @mcp.tool()
    def scene3d_guide(ctx: Context, topics: list[str] | None = None) -> str:
        """Wunjo 3D JS reference. Defaults to core. Request only needed topics together,
        e.g. ["core","motion","camera"]. Also geometry, math (scalar/vector), fcurve
        (modifiers), constraints (attachment, tracking, IK, limits), surfaces (paths, spline IK, shrinkwrap), actors, interaction, examples
        (full boxing scene), or all. For follow-ups omit topics already in context.
        """
        info = run(ctx, "guide", topics=topics or ["core"])
        return "\n".join(part for part in (info["guide"], info.get("example")) if part)

    @mcp.tool()
    def scene3d_list(ctx: Context) -> dict:
        """List project 3D scenes, providers, active scene ID, fps and size. Names can repeat."""
        return run(ctx,"list")

    @mcp.tool()
    def scene3d_read(ctx: Context, scene_id: str) -> dict:
        """Read embedded source, params, object UUIDs, keys, names and revision. For external scenes use the returned path and provider."""
        return run(ctx,"read",scene_id=scene_id)

    @mcp.tool()
    def scene3d_write(ctx: Context, source: str | None = None, name: str | None = None, seconds: float | None = None,
                      params: dict | None = None, scene_id: str = "", revision: str = "") -> dict:
        """Pass Scene.js source text directly to create a built-in scene or update it by scene_id AND revision.
        Wunjo runs the source and manages files. No shell or runtime setup is needed.
        Use scene3d_guide for missing topics. Existing source stays intact on error. Omit unchanged fields.
        Stage interactions with world targets and contact() on solved positions. Review reach_warnings
        and camera_warnings. Inspect scene3d_board before requesting approval. Opens the preview without producing video.
        """
        if not scene_id and not source:
            raise ValueError("Provide Scene.js for a new scene")
        return run(ctx, "write" if scene_id else "create", source=source, name=name, seconds=seconds,
                   params=params, scene_id=scene_id, revision=revision)

    @mcp.tool()
    def scene3d_duplicate(ctx: Context, scene_id: str, name: str | None = None) -> dict:
        """Create a separate built-in scene with independent object IDs."""
        return run(ctx,"duplicate",scene_id=scene_id,name=name)

    @mcp.tool()
    def scene3d_board(ctx: Context, scene_id: str, inline_image: bool = False):
        """Inspect up to nine time-labeled frames of a built-in scene without rendering video or importing media.
        Use inline_image=true to receive the image directly if local paths are inaccessible.
        """
        job = run(ctx,"board",scene_id=scene_id)
        if job.get("state") != "done":
            return "Still preparing. Check scene3d_status."
        return Image(path=job["path"]) if inline_image else _seen(job["path"])

    @mcp.tool()
    def scene3d_render(ctx: Context, scene_id: str) -> dict:
        """Only after user approval, render a new silent MP4 in Media. Check scene3d_status. No timeline changes."""
        return run(ctx,"render",scene_id=scene_id)

    @mcp.tool()
    def scene3d_status(ctx: Context) -> dict:
        """Last 3D job, job ID, progress, result path or error. Match job ID before using the result."""
        return run(ctx,"status")
