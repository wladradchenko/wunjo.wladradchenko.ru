# Wunjo Motion

Open **Media → Add Media → Motion Graphics…** or use the project bin's add menu.
Enter an optional name and choose **New scene**. Each composition starts
with a transparent `Scene.jsx` and four seconds in `motion.json`.
Add SVG elements to the group in `Scene.jsx`, then press **Preview**.
The checkerboard marks transparent areas. Toggle it to see your work
against a dark background. Both backgrounds are for preview only.
Select **Render clip** to save the source and add a silent MOV with an alpha channel to the
bin. Each composition renders as one clip. Drag it above your footage. Use
**Edit Clip** in the bin or **Edit Motion Graphics…** on the timeline to edit
it again. Re-rendering replaces the media for the existing clip.

## Editing several files

Open files from the scene tree. Use the wheel or the left and right arrows
to scroll the tab strip. Hover a tab to see the full path. Each tab keeps
its own draft, cursor and undo history while open. The curved arrows undo
and redo edits to the active file. **Reload current file** in the composition
menu retrieves the last version saved in the open project.

Click the cross, middle-click a tab or press Ctrl+W to close it. The file
stays in the scene tree. A star marks a draft. Closing a changed tab lets
you save or discard that file, or cancel. Closing the window offers the
same choice for all remaining drafts.

**Save source** (Ctrl+S), preview, playback and rendering save all edited
files to the open project. If another editor or an MCP client changed a
file in that set, the save stops before any drafts are written. Save the
project itself to persist the sources in the .wmproj file. Closing Motion
without rendering keeps saved changes. Only rendering updates the MOV.

The left column lists project compositions and virtual files. Press **Play**
to stream a silent preview from the current frame. The monitor requests
two short fragments at a time and refills the buffer as it plays. Pause or
seek to inspect a full-resolution frame and select objects. Playback does
not create a MOV or modify the bin.
The arrow beside **Render clip** opens save, batch render, duplicate, export
and delete actions. Duplicating assigns a fresh UUID. Remove linked clips
from the bin before deleting the composition.

## Project Bin media

Click **+** in **Media** or drag a full image or video from the Project Bin.
Choose the clip, optionally give it a short alias and click **Link**.
A new alias starts with a Latin letter and can contain letters, digits,
underscores and dashes. The editor supplies a name if the field is empty.
The first link in the untouched starter appears full frame when Scene.jsx
is open. For custom scenes put the cursor inside a JSX group and click
the insert icon next to the alias. Video snippets use frame and fps.

Click a media row or select a linked element in the preview and use
**Replace media**. Choose another image for an image or video for a video.
The reference stays the same in every component of this composition.
The minus button in the replacement dialog removes the link after confirmation.
The original stays in the bin. Remove any uses from the code as well.

Links use Project Bin clip UUIDs. Saving the project stores the bindings
beside the scene files without copying media or adding paths to JSX.
When moving a project include the original files. Relink offline clips in
the bin or replace a missing alias in Motion. Duplicating a composition
copies its bindings independently. Source export writes the references
to .motion-assets.json for inspection. It does not bundle linked originals.

The renderer reads local PNG/JPEG images and video from MP4, MOV and M4V
originals supported by FFmpeg. Use constant frame rates up to 120 fps.
Video time starts at the beginning of the original and holds the last
frame after its end. Timeline cuts, effects, masks and sound stay in the
editor. For an overlay that needs no source pixels, leave the footage on
the timeline and render a transparent composition above it.

```jsx
import {Picture, Video} from 'wunjo'

export default function Scene({width, height, frame, fps}) {
  return <>
    <Video src="asset://dancer" width={width} height={height} time={frame / fps}/>
    <Picture src="asset://logo" x={20} y={20} width={160} height={80} fit="contain"/>
  </>
}
```

## Chat and MCP

Choose **Create motion graphics** in a new chat to draft a request for a
five-second intro at the start of the timeline. Edit the request and send it when ready. This shortcut
leaves the current chat mode unchanged.

Choose **Commands → Motion Graphics** to enter the dedicated mode.
The **Skills** tab now shows only engine guides.
Checked guides apply for this mode in the current chat. Closing the mode
or switching sessions clears the selection. The ordinary project skill and
loop library is separate.

Both MCP profiles expose `motion_skills()` for the engine catalogue and
`motion_skills(name="motion-graphics")` for authoring instructions.
An external agent can call the same tools without the chat window.
Call `motion_scenes()` to find compositions and linked bin clips. Inspect a
candidate by ID using `motion_frames(scene_id)` for a labeled contact sheet
or `motion_frames(scene_id, frames=[0, 12, 24])` for specific frames.
Each request renders up to nine frames from the current document sources.
Set `inline_image=true` to return the picture to a client without file access.
Paths refer to temporary previews and can be reused by subsequent calls.
Open the virtual file list with `motion_scenes(scene_id)` and read a file
with `motion_read` before passing its revision to `motion_write`.

Read motion_skills("motion-media") for media, tracking and masks.
Use motion_assets(scene_id, include_bin=true) to list links and eligible
clips. Call motion_attach_asset(scene_id, bin_id, alias="dancer"), then
use its src in JSX with motion_write. To replace a link, pass its current
uuid as expected_uuid to motion_replace_asset(scene_id, alias, bin_id,
expected_uuid). Refresh links after a conflict. These calls exchange
metadata only. The renderer resolves links for each preview or render.

`motion_render(scene_id)` puts the rendered clip on the active timeline at
the playhead captured when rendering starts. Pass `position=0` to place an
intro at the start. The editor reuses existing instances in the sequence.
Set `add_to_timeline=false` to select the finished clip in the Project Bin
without inserting a new clip.
This is also how the Motion window's **Render clip** button works.
Check `motion_status()` for the matching job. The `timeline` field gives the
clip, track, start and preview frame. A `timeline_error` means the MOV was
imported but placement failed. Use `motion_frames` for a preview alone.

`motion_duplicate(scene_id, name)` copies the document sources to a new ID.
Omitting the name keeps the old display name. The copy has no bin clip.
`motion_delete(scene_id)` removes the source from the project. An unsaved
draft, linked bin clip or active render prevents deletion.
The timing, layout, control and transition guidance adapts concepts from
[Remotion's agent skills](https://github.com/remotion-dev/skills/tree/main/skills/remotion-best-practices)
to Wunjo's SVG renderer. The JSX snippets target Wunjo directly.

## Storage and transfer

Each scene has a permanent UUID, a display name and a map of virtual file
paths to UTF-8 strings. Wunjo stores scenes by UUID in the project property
`wunjo:docproperties.motionSources`. Names may repeat. The editor shows a
short ID next to each name. Use the full `scene_id` from `motion_create` or
`motion_scenes` for MCP requests. Each render job has a separate `id`.
The QML editor and the `motion_*` MCP tools use the same document.
**Export source…** writes a standalone copy to `<chosen folder>/<scene UUID>/`.
Existing folders are left intact. Changes to the exported copy do not sync back.

Each render has its own directory in the application's local data under
`motion-workspaces/<document UUID>/renders/`. Keep old MOVs while older
project versions or undo history may need them. The filename
`<name>--<scene UUID>.motion.mov` links a clip to its source by UUID.
Keep the UUID suffix when relocating media.
A missing render with matching embedded sources uses the editor's offline
placeholder. Open Motion and render that scene again. Opening a document
does not execute its JSX. To retain exact typography across computers,
transfer the rendered media too or install the same fonts. The source
includes embedded photos and video proxies. Rendered MOVs and system
fonts remain separate.

## Scene API

See [the sample](example/Scene.jsx). Default-export a React component from
`Scene.jsx`. It receives `frame` (zero-based), `frames`, `fps`, `width` and
`height`. Return SVG children such as a group, paths, text or shapes. The
renderer adds the outer SVG. Use SVG presentation attributes. Import local
JSX, JavaScript and JSON with relative paths. React is available globally.
Set `seconds` in `motion.json` (default 4, maximum 3600 per composition) and optionally
`preview` in seconds to initialize the frame field. Each frame runs in
a fresh QuickJS context. Use `tween(value, start, end, from=0, to=1)` for
clamped linear interpolation and `ease(t)` for smoothstep.

For long projects, split chapters into separate compositions so edits only
require rendering the affected clips. Seeking to a single frame evaluates
that frame directly. Playback keeps the original project coordinates and
frame numbers, with a maximum preview dimension of 720 pixels. A complex
scene may pause for buffering instead of skipping frames. Final rendering
always uses the full composition at project resolution.

The built-in `wunjo` module supplies React components and timing functions.

```jsx
import {Canvas, Group, Text, Sequence, spring} from 'wunjo'

export default function Scene({width, height, frame, fps}) {
  return <Canvas width={width} height={height} designWidth={1920} designHeight={1080}>
    <Sequence frame={frame} start={Math.round(fps * .25)}>{local =>
      <Group id="title" x={100} y={400 + 80 * (1 - spring(local, fps))}>
        <Text size={96} text="My title" fill="white"/>
      </Group>
    }</Sequence>
  </Canvas>
}
```

* `Canvas` fits and centers design coordinates inside the project frame.
  Omit `background` to keep unused pixels transparent.
* `Group` supports x, y, rotation in degrees, scale, originX and originY.
  `Path` draws a stroke progressively with `draw` from 0 to 1. For partial
  strokes, pass its actual length in SVG units as `length` and use `fill="none"`.
* `Sequence` displays its children from `start` for `duration` frames, or to
  the end by default. Its callback receives the local frame.
  `spring(frame, fps, {mass, stiffness, damping})` evaluates a damped
  oscillator at any frame. `bezier(x1, y1, x2, y2)(progress)` eases progress.
* `Blur` takes a unique filter name and a radius of 0 to 32 design units.
* `wunjo/ui` exports components for labels, buttons, cursors and selection
  outlines. `track(frame, [[frame,x,y], ...])` interpolates a list of numeric
  channels. `measure` and `wrap` use approximate Inter advance widths.

## Embedded media

Use a virtual file such as `media/photo.json` with `mime` and `base64` keys.
The MIME type must be `image/jpeg`, `image/png` or `video/mp4`. For video use
constant-frame-rate H.264 and include a numeric `fps` matching the source.
The encoded files count toward the scene limits. The renderer reserves
`media/*.json` for these payloads, so JSX refers to them by name.

```jsx
import {Crop, Video, Picture} from 'wunjo'

export default function Scene({frame, fps, width, height}) {
  return <>
    <Picture src="media/photo.json" width={width} height={height}/>
    <Crop name="detail" view={[200, 60, 640, 360]} x={40} y={40} width={500} radius={16}>
      <Video src="media/recording.json" time={frame/fps} width={1600} height={900}/>
    </Crop>
  </>
}
```

`Crop` uses a unique name and a source rectangle given as x, y, width
and height. `Picture` and `Video` support `cover`, `contain` and `stretch`
for `fit`. Set `time` in source seconds within the clip. A constant freezes
the frame. The decoder uses anonymous memory on Linux when supported.
Other systems use a temporary MP4 that is removed on close. No source
tree is extracted. Audio belongs on the timeline.

## Selecting objects

Use a stable `id` on Group, Text or Path, or `data-element` on plain SVG.
An optional `controls.json` maps IDs to editable string or number keys in
`data.json`. For the example above, create `data.json` with `{"title":"My title"}`,
import it with `import data from './data.json'`, change the text prop to
`text={data.title}` and set `controls.json` to `{"title":{"label":"Title","fields":["title"],"time":1}}`.
The optional time in seconds takes the editor to a representative frame
when an object is absent from the preview. A fresh preview updates the
selection map. Very fine strokes can be hard to click at its maximum
resolution of 960 pixels on the longer side. Use the element list instead.
After `motion_preview`, `motion_status` includes visible IDs and their bounds
in normalized frame coordinates measured from the top left.

The prototype supports up to 120 fps and 4096 × 2160 pixels or the portrait
equivalent. Each scene can contain 100 files up to 6 MiB total, with a
128 KiB limit per code file and 4 MiB per JSON file.
There is no DOM, network API or Node module loader. Only render trusted
scenes. The JavaScript limits are not an operating system sandbox.

## Development

### Future font support

Keep rendering offline. Consider a local font picker and a curated catalog
with pinned files. Validate size and format and sanitize imported fonts,
including fonts in third-party projects, before passing them to the renderer.
Only embed fonts with redistribution rights. Expose available families to
Motion agents without accepting arbitrary font URLs in JSX or MCP.

### Building and testing

The prepared JavaScript bundles and dependency notices in `assets/` ship
with Wunjo. Rebuild them after changes to the JS runtime or compiler using
`npm ci && npm run build` in this folder. The desktop renderer uses uv to
obtain the two pinned Python packages on first use. A build without uv needs
Python 3.10+ with the dependencies in the script header installed. FFmpeg
must support the qtrle encoder.

Use `--pick` with a preview frame to emit an ID-to-color map on stdout and
a `.pick.png` selection map for marked scenes. MOV rendering accepts
`--jobs 1` through `--jobs 12` and defaults to at most four workers.

From the repository root, run the renderer or checks directly.

```sh
uv run --script portable/data/motion/render.py tests/motion/fixtures/chart --frame 45 --output preview.png
uv run --script portable/data/motion/render.py tests/motion/fixtures/chart --output chart.mov
uv run --script tests/motion/check_render.py
uv run --script tests/motion/check_mcp.py
```
