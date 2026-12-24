# SPDX-License-Identifier: GPL-3.0-only
"""Optional reference generator executed by Blender 5.3 in a factory scene."""
import json
from pathlib import Path
import sys

import bpy

# Store evaluated socket values as attributes on the default cube.
obj = bpy.context.object
tree = bpy.data.node_groups.new('test', 'GeometryNodeTree')
for side in ('INPUT', 'OUTPUT'):
    tree.interface.new_socket(name='Geometry', in_out=side, socket_type='NodeSocketGeometry')
g = obj.modifiers.new('Math test', 'NODES')
g.node_group = tree
prev = tree.nodes.new('NodeGroupInput').outputs[0]
maths = {}
for (kind, tp) in [('math', 'ShaderNodeMath'), ('vector', 'ShaderNodeVectorMath')]:
    for val in getattr(bpy.types, tp).bl_rna.properties['operation'].enum_items:
        op = val.identifier
        if not op:
            continue
        node = tree.nodes.new(tp)
        node.operation = op
        out = next(sock for sock in node.outputs if sock.enabled)
        store = tree.nodes.new('GeometryNodeStoreNamedAttribute')
        store.data_type = 'FLOAT_VECTOR' if out.type == 'VECTOR' else 'FLOAT'
        store.domain = 'POINT'
        key = kind + '_' + op
        store.inputs['Name'].default_value = key
        tree.links.new(prev, store.inputs['Geometry'])
        tree.links.new(out, store.inputs['Value'])
        prev = store.outputs[0]
        maths[key] = node
tree.links.new(prev, tree.nodes.new('NodeGroupOutput').inputs[0])


def math_values(a, b, c, f):
    for (key, node) in maths.items():
        for (i, sock) in enumerate(node.inputs):
            if not sock.enabled:
                continue
            if key.startswith('math_'):
                sock.default_value = [a[0], b[0], c[0]][i]
            elif sock.type == 'VECTOR':
                sock.default_value = [a, b, c][i]
            else:
                sock.default_value = f
    bpy.context.view_layer.update()
    geo = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    result = {}
    for key in maths:
        v = geo.attributes[key].data[0]
        result[key] = list(v.vector) if hasattr(v, 'vector') else v.value
    return dict(args=[a, b, c, f], out=result)


inputs = [
    ([0.7, -0.35, 1.25], [0.4, 0.71, -0.3], [0.2, -2, 0.6], 0.61),
    ([-1.5, 2.5, -0.5], [2, -1, 1], [0.25, 0.5, 0.8], 1.4),
    ([0, 0, 0], [0, 0, 0], [0, 0, 0], 0),
    ([-0.7, 0.4, 0], [0.65, 0.1, 0.8], [0.6, 0.5, 0.1], 0.9),
    ([2, -2, 8], [0, 0, 0], [0, 0, 0], 0.1),
    ([0.3, 0, 0], [1, 0, 0], [-1, 0, 0], 1),
    ([0.42, 0.12, -0.85], [0.41, 0.52, -0.1], [0.1, 0.21, 0.15], 0.4),
]
data = {'nodes': [math_values(*args) for args in inputs]}

obj.modifiers.remove(g)

# Compare a unit transition over 100 frames, with a 30-frame elastic period.
for x in (0, 1):
    obj.location.x = x
    obj.keyframe_insert(data_path='location', index=0, frame=x * 100)
fc = obj.animation_data.action.layers[0].strips[0].channelbags[0].fcurves[0]
data['ease'] = {}
for name in bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items:
    if not name.identifier:
        continue
    samples = {}
    for direction, mode in [('auto', 'AUTO'), ('in', 'EASE_IN'), ('out', 'EASE_OUT'), ('inOut', 'EASE_IN_OUT')]:
        # Updating the curve may reallocate its keyframes.
        p = fc.keyframe_points[0]
        p.interpolation = name.identifier
        p.easing = mode
        if name.identifier == 'ELASTIC':
            p.amplitude = 1
            p.period = 30
        fc.update()
        samples[direction] = [fc.evaluate(i) for i in range(101)]
    data['ease'][name.identifier] = samples

# Separate linear base curve to measure each modifier in isolation.
obj.animation_data_clear()
for (x, y) in [(0, 1), (4, 3), (9, -1)]:
    obj.location.x = y
    obj.keyframe_insert(data_path='location', index=0, frame=x)
fc = obj.animation_data.action.layers[0].strips[0].channelbags[0].fcurves[0]
for p in fc.keyframe_points:
    p.interpolation = 'LINEAR'
fc.update()
frames = [-11, -9, -3, 0, 1, 2.5, 4, 7, 8, 9, 11, 18, 19]
configs = [
    dict(type='GENERATOR', coefficients=[0.25, 0.5]),
    dict(type='FNGENERATOR', function_type='SINC', phase_multiplier=0.2, use_additive=True),
    dict(type='ENVELOPE', points=[[0, -1, 2], [6, -0.5, 0.5], [10, 0, 1]]),
    dict(type='CYCLES', mode_before='MIRROR', mode_after='REPEAT_OFFSET'),
    dict(type='NOISE', phase=2.7, scale=1.5, depth=2, offset=0.2, strength=0.8),
    dict(type='LIMITS', min_x=1, max_x=8, min_y=0.2, max_y=2.5),
    dict(type='STEPPED', frame_step=3, frame_offset=1),
    dict(type='SMOOTH', sigma=0.5, filter_width=2),
]
data['mods'] = []
data['frames'] = frames
for m in configs:
    item = fc.modifiers.new(m['type'])
    for (k, v) in m.items():
        if k == 'type':
            continue
        if k == 'points':
            for (x, a, b) in v:
                pt = item.control_points.add(x)
                (pt.min, pt.max) = (a, b)
            continue
        if m['type'] == 'LIMITS':
            setattr(item, 'use_' + k, True)
        setattr(item, k, v)
    data['mods'].append(dict(settings=m, out=[fc.evaluate(i) for i in frames]))
    fc.modifiers.remove(item)
Path(sys.argv[-1]).write_text(json.dumps(data, allow_nan=False), encoding='utf-8')
