# SPDX-License-Identifier: GPL-3.0-only
"""Evaluate actual Blender constraints. Coordinates are numeric XYZ in both engines."""
import json
from math import radians, degrees
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def obj(data=None, at=(0, 0, 0), angles=(0, 0, 0), scale=(1, 1, 1)):
    item = bpy.data.objects.new("fixture", data)
    bpy.context.scene.collection.objects.link(item)
    item.location = at
    item.rotation_euler = tuple(map(radians, angles))
    item.scale = scale
    return item


results = {}


def evaluate(kind, owner, target=None, **options):
    c = owner.constraints.new(kind)
    if kind == "CHILD_OF":
        c.set_inverse_pending = False
    if target is not None:
        c.target = target
    for k, v in options.items():
        setattr(c, k, v)
    bpy.context.view_layer.update()
    m = owner.matrix_world.copy()
    xyz, q, size = m.decompose()
    pose = [*xyz, q.x, q.y, q.z, q.w, *size]
    if kind in ("COPY_ROTATION", "LIMIT_ROTATION"):
        results[kind] = list(map(degrees, m.to_euler("XYZ")))
    elif kind in ("COPY_SCALE", "LIMIT_SCALE", "MAINTAIN_VOLUME"):
        results[kind] = list(size)
    elif kind in ("COPY_TRANSFORMS", "CHILD_OF", "PIVOT"):
        results[kind] = pose
    elif kind in ("DAMPED_TRACK", "TRACK_TO", "LOCKED_TRACK", "STRETCH_TO"):
        results[kind] = list(q @ Vector((0, 1, 0) if kind == "STRETCH_TO" else (0, 0, 1)))
        if kind != "STRETCH_TO":
            results[kind].extend(q @ Vector((0, 1, 0)))
        if kind == "STRETCH_TO":
            results[kind].append(size.y)
    else:
        results[kind] = list(xyz)


target = obj(at=(3, 4, 5), angles=(20, 30, 40), scale=(2, 3, 4))
for channel in ("LOCATION", "ROTATION", "SCALE", "TRANSFORMS"):
    evaluate("COPY_"+channel, obj(), target)
evaluate("LIMIT_LOCATION", obj(at=(3, -2, 1)), use_max_x=True, max_x=2, use_min_y=True, min_y=0)
evaluate("LIMIT_SCALE", obj(scale=(3, 2, 1)), use_max_x=True, max_x=2, use_min_z=True, min_z=2)
evaluate("LIMIT_ROTATION", obj(angles=(25, 10, -20)), use_limit_x=True, min_x=0, max_x=radians(10))
evaluate("LIMIT_DISTANCE", obj(at=(3, 4, 0)), obj(), distance=2, limit_mode="LIMITDIST_INSIDE")
evaluate("MAINTAIN_VOLUME", obj(scale=(1, 4, 1)), free_axis="SAMEVOL_Y", volume=1)
evaluate("TRANSFORM", obj(), target, from_max_x=6, to_max_x=4)
evaluate("FLOOR", obj(at=(2, -1, 1)), obj(), floor_location="FLOOR_Y", offset=.25)
evaluate("CHILD_OF", obj(at=(1, 0, 0)), obj(at=(2, 3, 4), angles=(0, 0, 90), scale=(2, 2, 2)))
evaluate("PIVOT", obj(at=(2, 0, 0), angles=(0, 0, 90)), obj(at=(1, 0, 0)), rotation_range="ALWAYS_ACTIVE")
evaluate("DAMPED_TRACK", obj(), target, track_axis="TRACK_Z")
evaluate("TRACK_TO", obj(), target, track_axis="TRACK_Z", up_axis="UP_Y")
evaluate("LOCKED_TRACK", obj(), target, track_axis="TRACK_Z", lock_axis="LOCK_Y")
evaluate("STRETCH_TO", obj(), target, rest_length=1, volume="NO_VOLUME")

mesh = bpy.data.meshes.new("surface")
mesh.from_pydata([(0, 0, 0), (2, 0, 0), (0, 2, 0)], [], [(0, 1, 2)])
evaluate("SHRINKWRAP", obj(at=(1.5, 1, 2)), obj(mesh), shrinkwrap_type="NEAREST_SURFACE")


def curve(points):
    data = bpy.data.curves.new("path", "CURVE")
    data.dimensions = "3D"
    data.use_path = True
    spline = data.splines.new("POLY")
    spline.points.add(len(points)-1)
    for v, p in zip(spline.points, points):
        v.co = (*p, 1)
        v.radius = 0
    return obj(data)


track = curve([(0, 0, 0), (0, 2, 0), (4, 2, 0)])
evaluate("FOLLOW_PATH", obj(), track, use_fixed_location=True, offset_factor=.75)
evaluate("CLAMP_TO", obj(at=(1, 0, 0)), track, main_axis="CLAMPTO_X")


def arm(kind, target):
    rig = obj(bpy.data.armatures.new("limb"))
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    a, b = bones.new("upper"), bones.new("lower")
    a.head, a.tail = (0, 0, 0), (0, 1, 0)
    b.head, b.tail, b.parent, b.use_connect = a.tail, (0, 2, 0), a, True
    bpy.ops.object.mode_set(mode="OBJECT")
    upper, lower = rig.pose.bones["upper"], rig.pose.bones["lower"]
    c = lower.constraints.new(kind)
    c.target = target
    c.chain_count = 2
    if kind == "IK":
        c.use_stretch = False
        c.pole_target = obj(at=(2, 0, 0))
        upper.rotation_mode = "XYZ"
        upper.rotation_euler.z = -.3
        lower.rotation_mode = "XYZ"
        lower.rotation_euler.z = .6
    bpy.context.view_layer.update()
    results[kind] = [*upper.tail, *lower.tail]


arm("IK", obj(at=(0, 1.2, 0)))
arm("SPLINE_IK", curve([(0, 0, 0), (0, 1, 0), (1, 1, 0)]))
Path(sys.argv[-1]).write_text(json.dumps(results, allow_nan=False), encoding="utf-8")
