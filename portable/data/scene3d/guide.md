# Wunjo 3D Scene

Use the named plugin if requested, or a saved scene's own provider. Never overwrite external projects.
For a project scene, scene3d_read returns embedded source when builtin=true, or the path and provider when builtin=false. Use the exact path from the user or the tool for external files. A standalone GLB can be previewed in the 3D tab.

Author built-in scenes directly through scene3d_* tools. Wunjo stores and runs Scene.js. Send its source as text, without shell commands, directory searches, temporary files or runtime checks. Correct errors using the tool response. If a storyboard path is inaccessible, call scene3d_board with inline_image=true.

Create with scene3d_write(name, seconds, source, optional params) using named arguments. To edit, scene3d_read the full scene_id, preserve object keys and pass scene_id and exact revision. Omit unchanged fields. A params update replaces the entire object. Match chat UUIDs to objects in the read result. Plain names are not selections.

Use simple solid colours and readable silhouettes for motion references. For intended touches check contact() on solved points. Review reach_warnings and camera_warnings. Fix misses, sliding feet and framing. The preview opens automatically. Inspect scene3d_board, show the storyboard with timings and wait for approval before scene3d_render. Each render adds a new silent video to Media. No timeline placement.

Scene.js runs once per frame. Plain JS, no imports, files or network. Y up, front +Z, metres, degrees. Destructure needed API functions. frame=0..frames-1, time=frame/fps, t=0..1, aspect=width/height. Animate transforms and one camera. Keep unique keys, names, owners, order, hierarchy, colours and materials fixed across frames. Give objects short names in the user's language. Maximum 4096 nodes including camera and groups, 14400 frames, 600000 node samples.

```js
function scene({t,box,camera}) {
    box('cart',[2*t-1,.3,0],[1,.6,.5],'#2783da',{name:'Cart'})
    camera([0,1,4],[0,.3,0])
}
```

Fetch only missing scene3d_guide topics together. geometry for shapes, groups and lights, motion for paths, easing, springs, inertia, delayed chains and steps, math for scalar/vector operations, fcurve for modifiers, constraints for attachment, tracking, IK and limits, surfaces for paths, spline IK and shrinkwrap, actors for rigs and IK, interaction for contacts, camera for shot(), cuts(), tracking and framing, examples for a full boxing shot. Use all for the complete reference.
