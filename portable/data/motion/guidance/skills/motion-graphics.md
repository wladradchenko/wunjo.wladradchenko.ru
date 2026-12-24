---
name: motion-graphics
description: Create or edit animated titles, charts and vector overlays as React and SVG motion scenes in Wunjo.
---

Wunjo stores virtual files in the project and runs React/SVG for you.
Author through motion_* tools. Skip shell commands, directory searches,
temporary files, Node checks and package installation. Pass source text
directly to motion_write and use tool errors to correct the composition.

Start with motion_scenes() to inspect all compositions, project size and fps.
Use scene_id, seconds, frame_count, preview_frame and linked bin_ids to
identify candidates. If timing is missing, inspect motion.json for errors.
Inspect candidates with motion_frames(scene_id) before choosing. This shows
a labeled contact sheet even before the first render. For a specific range,
pass frames=[12, 16, 20] within 0 through frame_count minus one. Use up to
nine indices. If you cannot open a returned path, request inline_image=true.
Check the source when the client cannot see images. Do not guess from names.
Read motion_skills(name) for each relevant part of the job.
Use motion-timing for sequences, motion-controls for editable fields,
motion-type for titles and motion-vectors for charts. Read motion-media for
user images, footage, replacing media, tracking, object masks or compositing.
Inspect motion_assets(scene_id) before editing a scene with project media.
Names may repeat. Use the full scene_id for all operations on a scene.
For a variation, use motion_duplicate(scene_id, name) and edit the returned
new ID. The original and its linked clips stay intact. Only use motion_delete
on an explicitly requested, unambiguous scene_id. Do not remove linked bin
clips to bypass a rejection. Verify the resulting list with motion_scenes().
These tools act on Wunjo Motion sources. Timeline transitions use different
IDs and commands. Import existing local Lottie JSON with import_media.
For a new scene, motion_create(name) gives you its scene_id and two files.
Scene.jsx starts transparent. motion.json sets a four-second duration.
Create components, data.json and controls.json as needed with motion_write
without a revision for new files.
Each scene produces one clip. Inspect the files with motion_scenes(scene_id)
and motion_read(scene_id, file). Use motion_write
with the returned revision to change only the necessary files. Read again
on conflict. Nested files use relative paths such as components/Title.jsx.

Scene.jsx must export a default React component. The outer SVG is supplied.
Use SVG presentation attributes, groups, paths, gradients and text.
Use relative imports within the scene (.js, .jsx or .json), React and
the built-in 'wunjo' module. The latter exports Canvas, Group, Text, Path,
Sequence, spring(frame, fps, options) and bezier(x1, y1, x2, y2).
Limit the scene to 100 files and 6 MiB total, up to 128 KiB per code file
and 4 MiB per JSON file.
For Project Bin media, call motion_attach_asset and use its exact src,
such as "asset://dancer", in Picture or Video from 'wunjo'. Supply width,
height and, for Video, time in source seconds. Reuse existing embedded
media paths such as "media/lake.json".
Use Crop with a unique name and view={[x,y,width,height]} for a close-up.
Blur accepts a unique name and radius 0 to 32. Use Label, Button, Cursor,
Selection, measure, track and wrap from 'wunjo/ui'. Avoid reading large
media/*.json payloads. There is no DOM, external file access or network.
Set "seconds" in motion.json to a number greater than 0 and at most 3600 (one hour).
For long edits, prefer separate clips for independently revised chapters.
Compute poses directly from the frame index. Avoid replaying earlier frames.
Use "preview" for a representative time in seconds.
The project sets width, height and fps. Frames start at zero. Every frame
is evaluated independently. Use tween(value, start, end, from=0, to=1)
for clamped interpolation and ease(t) for smoothstep.

```jsx
export default function Scene({frame, frames, fps, width, height}) {
  const t = ease(tween(frame, 0, fps * 0.45))
  return <text x={width/2} y={height*(0.6-0.1*t)} opacity={t}
    textAnchor="middle" fontSize={height/12} fill="white">Hello</text>
}
```

To make items selectable, give Group, Text or Path a stable id or use
data-element on raw SVG. Expose editable strings and numbers in data.json
and associate the keys with IDs in controls.json. For example,
`{"title":{"label":"Title","fields":["title"],"time":1}}` lets the user
select the title, jump to one second and change its text. Edit data.json
directly for such changes. Avoid requesting large static path files.

Preview with motion_preview(scene_id, frame) at meaningful frames.
Read motion_status() immediately afterward for the latest preview's elements.
Match scene_id and frame. Each element includes id, x, y, width and height
in normalized coordinates relative to the top left of the frame. Check the
result against the brief. Stop here for a preview-only or source-only request.

Finish a new animation in the editor with motion_render(scene_id). For an
intro at the start, pass position=0. Otherwise the default is the playhead
when rendering starts. For a bin-only request pass add_to_timeline=false.
Re-rendering updates existing uses in place. Do not insert a second copy.
Use the editor renderer directly. Only export a separate MP4 or run an
external encoder if the user explicitly requests a separate file.
Match the job id and poll motion_status() until done or failed. Check the
result before claiming success. For bin-only delivery, verify binIds and
tell the user which clip is selected in the Project Bin. If timeline_error
is present, explain that the clip is in the Project Bin and placement failed.
When timeline is present, verify it with render_frame(frame=timeline.preview_frame)
and tell the user the clip name, track and start time. Project saves include
the sources.
