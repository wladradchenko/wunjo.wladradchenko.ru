# SPDX-License-Identifier: GPL-3.0-only
# /// script
# requires-python = ">=3.10"
# dependencies = ["quickjs-ng==0.18.0.2"]
# ///
"""Bake a Wunjo motion script into one self-contained, seekable glTF animation."""
import json
import math
from pathlib import Path
import re
import struct
import sys
import uuid

import quickjs


def geometry(kind):
    positions, normals, triangles = [], [], []
    def face(points, normal):
        i = len(positions)
        positions.extend(points)
        normals.extend([normal] * len(points))
        for j in range(1, len(points)-1):
            triangles.extend((i, i+j, i+j+1))
    if kind == "box":
        for axis in range(3):
            for sign in [-1, 1]:
                def point(u, v):
                    p = [sign*.5, u*sign*.5, v*.5]
                    return p[-axis:] + p[:-axis]
                face([point(-1,-1), point(1,-1), point(1,1), point(-1,1)], [x*2 for x in point(0,0)])
    else:
        n = 28
        ring = [(math.cos(i*math.tau/n), math.sin(i*math.tau/n)) for i in range(n)]
        if kind == "cylinder":
            face([(x*.5, -.5, z*.5) for x,z in ring], (0,-1,0))
            face([(x*.5, .5, z*.5) for x,z in reversed(ring)], (0,1,0))
        base = len(positions)
        steps = 18 if kind == "sphere" else 1
        for j in range(steps+1):
            a = math.pi*(j/steps-.5)
            for i,(x,z) in enumerate(ring):
                normal = (x*math.cos(a), math.sin(a), z*math.cos(a)) if steps > 1 else (x,0,z)
                normals.append(normal)
                positions.append([v*.5 for v in normal] if steps > 1 else [x*.5,j-.5,z*.5])
                if j < steps:
                    k, l = base+j*n+i, base+j*n+(i+1)%n
                    triangles.extend((k,k+n,l,l,k+n,l+n))
    return positions, normals, triangles


class Glb:
    def __init__(self):
        self.data = bytearray()
        self.doc = dict(asset=dict(version="2.0", generator="Wunjo 3D"), scene=0, scenes=[dict(nodes=[])],
                        nodes=[], meshes=[], materials=[], cameras=[], bufferViews=[], accessors=[])
        self.shapes, self.colors, self.meshes = {}, {}, {}

    def accessor(self, rows, size, indices=False):
        values = [v for row in rows for v in row] if size > 1 else rows
        offset = len(self.data)
        self.data.extend(struct.pack("<%d%s" % (len(values), "H" if indices else "f"), *values))
        view = dict(buffer=0, byteOffset=offset, byteLength=len(self.data)-offset)
        self.data.extend(bytes(-len(self.data) % 4))
        self.doc["bufferViews"].append(view)
        cols = list(zip(*rows)) if size > 1 else [values]
        self.doc["accessors"].append(dict(bufferView=len(self.doc["bufferViews"])-1, count=len(rows),
            componentType=5123 if indices else 5126, type="SCALAR" if size == 1 else f"VEC{size}",
            min=list(map(min, cols)), max=list(map(max, cols))))
        return len(self.doc["accessors"])-1

    def mesh(self, kind, material, custom):
        key = (kind, material)
        if key in self.meshes:
            return self.meshes[key]
        if kind not in self.shapes:
            if kind in ("box", "sphere", "cylinder"):
                p, n, i = geometry(kind)
            elif kind in custom:
                p, n, i = mesh_data(custom[kind])
            else:
                raise ValueError(f"Unknown mesh {kind}")
            self.shapes[kind] = (dict(POSITION=self.accessor(p, 3), NORMAL=self.accessor(n, 3)), self.accessor(i, 1, True))
        if material not in self.colors:
            color, roughness, metal, glow = material
            self.colors[material] = len(self.colors)
            rgb = linear_rgb(color)
            self.doc["materials"].append(dict(
                pbrMetallicRoughness=dict(baseColorFactor=rgb+[1], metallicFactor=metal, roughnessFactor=roughness),
                emissiveFactor=[v * glow for v in rgb]))
        attrs, indices = self.shapes[kind]
        self.meshes[key] = len(self.meshes)
        self.doc["meshes"].append(dict(primitives=[dict(attributes=attrs, indices=indices, material=self.colors[material])]))
        return self.meshes[key]

    def light(self, node, spec):
        kind, color, intensity, distance, angle = spec
        if kind not in ("point", "spot", "directional") or not 0 <= intensity <= 100000:
            raise ValueError("Invalid light type or intensity")
        light = dict(type=kind, color=linear_rgb(color), intensity=intensity)
        if kind != "directional" and distance:
            if not 0 < distance <= 100000:
                raise ValueError("Invalid light range")
            light["range"] = distance
        if kind == "spot":
            if not 0 < angle < 90:
                raise ValueError("Spot half-angle must be between 0 and 90 degrees")
            light["spot"] = dict(innerConeAngle=math.radians(angle*.6), outerConeAngle=math.radians(angle))
        extension = "KHR_lights_punctual"
        self.doc["extensionsUsed"] = [extension]
        lights = self.doc.setdefault("extensions", {extension: {"lights": []}})[extension]["lights"]
        if len(lights) >= 6:
            raise ValueError("Use at most 6 lights")
        node["extensions"] = {extension: {"light": len(lights)}}
        lights.append(light)

    def write(self, path):
        self.doc["buffers"] = [dict(byteLength=len(self.data))]
        header = json.dumps(self.doc, separators=(",",":"), allow_nan=False).encode()
        header += b" " * (-len(header)%4)
        with open(path, "xb") as out:
            out.write(struct.pack("<4sIIII",b"glTF",2,28+len(header)+len(self.data),len(header),0x4e4f534a))
            out.write(header)
            out.write(struct.pack("<I4s",len(self.data),b"BIN\0"))
            out.write(self.data)


def vector(value, n):
    if not isinstance(value,list) or len(value)!=n or not all(type(x) in (float,int) and abs(x)<=100000 for x in value):
        raise ValueError(f"Expected {n} finite coordinates")
    return value


def linear_rgb(color):
    if not isinstance(color, str) or not re.fullmatch("#[0-9a-fA-F]{6}", color):
        raise ValueError("Use #RRGGBB colours")
    return [(v/255)**2.2 for v in bytes.fromhex(color[1:])]


def mesh_data(data):
    positions, indices = data["vertices"], data["indices"]
    if not 3 <= len(positions) <= 65535 or not 3 <= len(indices) <= 393210 or len(indices) % 3:
        raise ValueError("Invalid vertex or triangle count")
    if any(type(i) is not int or i < 0 or i >= len(positions) for i in indices):
        raise ValueError("Triangle index out of range")
    points = [vector(p, 3) for p in positions]
    normals = [[0., 0., 0.] for _ in points]
    for start in range(0, len(indices), 3):
        triangle = indices[start:start+3]
        a, b, c = (points[i] for i in triangle)
        x, y, z = (b[i]-a[i] for i in range(3))
        u, v, w = (c[i]-a[i] for i in range(3))
        normal = (y*w-z*v, z*u-x*w, x*v-y*u)
        for index in triangle:
            for axis in range(3):
                normals[index][axis] += normal[axis]
    for i, normal in enumerate(normals):
        length = math.hypot(*normal)
        normals[i] = [v/length for v in normal] if length else [0, 1, 0]
    return points, normals, indices


def build(spec, path):
    fps, frames = spec["fps"], spec["frames"]
    if not 1 <= fps <= 240 or not 1 <= frames <= 14400 or not .01 <= spec["aspect"] <= 100:
        raise ValueError("Invalid shot duration, frame rate or aspect")
    vm = quickjs.Context()
    vm.set_memory_limit(64*1024*1024)
    vm.set_max_stack_size(1024*1024)
    vm.set_time_limit(2)
    for module in ("stage.js", "motion.js", "math.js", "fcurve.js", "constraints.js", "camera.js", "geometry.js", "figure.js", "arena.js"):
        vm.eval(Path(__file__).with_name(module).read_text(encoding="utf-8"))
    vm.eval('"use strict";\n'+spec["source"])
    params = json.dumps(spec.get("params",{}),allow_nan=False)
    aspect = spec["aspect"]
    vm.eval(f"const evaluateFrame = f => sample(f,{fps},{frames},{params},{aspect})")
    glb = Glb()
    tracks, fov, objects, ids = {}, [], {}, {}
    cuts, camera_warnings = set(), {}
    namespace = uuid.UUID(spec["id"])
    for frame in range(frames):
        nodes = json.loads(vm.eval(f"evaluateFrame({frame})"))
        if not isinstance(nodes,list) or not 2<=len(nodes)<=4096 or len(nodes)*frames>600000:
            raise ValueError("Use 1–4095 scene nodes and at most 600000 node samples per shot")
        layout = [(n["id"], n["kind"], n["name"], n["parent"], n["owner"], n["color"],
                   n["surface"], n.get("light")) for n in nodes]
        if not frame:
            initial = layout
            custom = json.loads(vm.eval("JSON.stringify(stageGeometry)"))
            if sum(len(shape["vertices"]) for shape in custom.values()) > 200000:
                raise ValueError("Use at most 200000 custom mesh vertices")
            ids = {n["id"]:i for i,n in enumerate(nodes)}
            if len(ids)!=len(nodes) or sum(n["kind"]=="camera" for n in nodes)!=1:
                raise ValueError("Use a unique key for each object and one camera")
        elif layout != initial:
            raise ValueError(f"Frame {frame}: keep the same nodes, colours, names and order across frames")
        for i,n in enumerate(nodes):
            key, kind, name, parent, owner, color, surface, light = layout[i]
            if not frame:
                if not all(isinstance(s,str) and s.strip() and len(s)<=120 and s.isprintable() for s in (key,name)):
                    raise ValueError("Every node needs a printable key and name up to 120 characters")
                if owner not in ids or nodes[ids[owner]]["kind"] in ("camera", "light") and owner != key:
                    raise ValueError(f"Invalid shape or owner for {key}")
                uid = uuid.uuid5(namespace,owner).hex
                obj = dict(name="wj_"+uid+"_"+str(i), extras={"id":key,"name":name,"owner":owner})
                glb.doc["nodes"].append(obj)
                if parent:
                    if parent not in ids or ids[parent]>=i or nodes[ids[parent]]["kind"]!="group":
                        raise ValueError(f"Declare parent group before {key}")
                    glb.doc["nodes"][ids[parent]].setdefault("children",[]).append(i)
                else:
                    glb.doc["scenes"][0]["nodes"].append(i)
                if kind=="camera":
                    obj["camera"]=0
                elif kind == "light":
                    glb.light(obj, light)
                else:
                    if kind != "group":
                        if any(v < 0 or v > 1 for v in vector(surface, 3)):
                            raise ValueError("roughness, metal and glow must be in 0..1")
                        obj["mesh"] = glb.mesh(kind, (color, *surface), custom)
                    objects[uid]=dict(key=owner,name=nodes[ids[owner]]["name"])
            if kind=="camera":
                angle = n["fov"]
                if not 1<=angle<=175:
                    raise ValueError("Vertical field of view must be 1–175 degrees")
                fov.append(angle)
                if n.get("cut"):
                    cuts.add(frame)
                for warning in n.get("warnings", []):
                    key = tuple(warning.get(field) for field in ("subject", "reason", "by"))
                    if key in camera_warnings or len(camera_warnings) < 12:
                        entry = camera_warnings.setdefault(key, dict(warning, frame=frame, count=0))
                        entry.update(last_frame=frame, count=entry["count"]+1)
            q=vector(n["q"],4)
            norm=math.hypot(*q)
            if norm<1e-8:
                raise ValueError("Invalid rotation")
            q=[v/norm for v in q]
            for prop,val in (("translation",vector(n["at"],3)),("rotation",q),("scale",vector(n["size"],3))):
                track=tracks.setdefault((i,prop),[])
                if prop=="rotation" and track and sum(x*y for x,y in zip(val,track[-1]))<0:
                    val=[-x for x in val]
                track.append(val)
        if frame%10==0:
            print(frame*100//frames, flush=True)
    glb.doc["cameras"].append(dict(type="perspective",perspective=dict(yfov=math.radians(fov[0]),aspectRatio=spec["aspect"],znear=.01,zfar=10000)))
    channels,samplers=[],[]
    times=None
    for (idx,prop),values in tracks.items():
        glb.doc["nodes"][idx][prop]=values[0]
        if all(v==values[0] for v in values):
            continue
        interpolation = "LINEAR"
        if cuts and "camera" in glb.doc["nodes"][idx]:
            # Qt's GLB importer merges consecutive equal keys, then interpolates
            # across the gap even for STEP. Add a distinct subframe sample to
            # anchor the departing shot without perturbing any actual frame.
            interpolation = "STEP"
            keys, samples = [], []
            for i, value in enumerate(values):
                if i in cuts and values[i-1] != value:
                    keys.append((i-.2)/fps)
                    hold = [a + (b-a)*1e-5 for a, b in zip(values[i-1],value)]
                    if prop == "rotation":
                        length = math.hypot(*hold)
                        hold = [v/length for v in hold]
                    samples.append(hold)
                keys.append(i/fps)
                samples.append(value)
            input_times = glb.accessor(keys,1)
            values = samples
        else:
            if times is None:
                times=glb.accessor([i/fps for i in range(frames)],1)
            input_times = times
        channels.append(dict(sampler=len(samplers),target=dict(node=idx,path=prop)))
        samplers.append(dict(input=input_times,output=glb.accessor(values,len(values[0])),interpolation=interpolation))
    if channels:
        glb.doc["animations"]=[dict(channels=channels,samplers=samplers)]
    # RuntimeLoader creates models depth first and drops the glTF node names.
    # Store the selectable owner for each primitive in this same traversal.
    owners = []
    pending = glb.doc["scenes"][0]["nodes"][::-1]
    while pending:
        index = pending.pop()
        node = glb.doc["nodes"][index]
        if "mesh" in node:
            owners.append(uuid.uuid5(namespace,node["extras"]["owner"]).hex)
        pending.extend(reversed(node.get("children",[])))
    misses = json.loads(vm.eval("JSON.stringify(Array.from(stageReach.values()))"))
    warnings = [dict(limb=item["key"], frame=item["frame"], unreachable_cm=round(item["gap"]*100, 1))
                for item in sorted(misses, key=lambda item: -item["gap"])[:12]]
    glb.write(path)
    result = dict(objects=objects, owners=owners, verticalFov=fov if min(fov)!=max(fov) else [], reach_warnings=warnings)
    if camera_warnings:
        result["camera_warnings"] = list(camera_warnings.values())
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(build(json.load(sys.stdin.buffer),sys.argv[1]),separators=(",",":")))
    except Exception as exc:
        print(str(exc)[:1000], file=sys.stderr)
        sys.exit(1)
