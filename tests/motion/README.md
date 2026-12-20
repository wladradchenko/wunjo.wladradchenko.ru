# Motion renderer fixtures

These scenes are for testing only. Run the checks from the repository root.
The app ships a blank scene and the renderer. It never installs this directory.

```sh
uv run --script tests/motion/check_render.py
uv run --script tests/motion/check_mcp.py
uv run --script portable/data/motion/render.py tests/motion/fixtures/prompt --width 1920 --height 1020 --fps 60 --frame 315 --output prompt.png
```

## Load testing

The renderer checks exercise playback separately from full MOV export.
They compare fragments at the end of an hour with individually rendered
frames and check that each fragment can be displayed before the next
request. To check the editor, set a scene to 3600 seconds at 25 fps and
display `frame` in a text layer. Start at frame 45000, pause, resume and
seek to 89966. The preview should end on frame 89999. Check that the
visible number follows the inspector, including across fragment boundaries,
and that playback creates no bin clip.

Run the same chart at different durations, using four workers at
640 × 360 by default. The benchmark renders each MOV to a temporary folder,
checks its frame count with ffprobe and removes it before the next run.
Peak RSS is sampled every 50 ms across the renderer, workers and FFmpeg.
This sum can count shared pages multiple times. Compare runs on the same
machine with the same resolution, fps and number of workers.

```sh
uv run --script tests/motion/benchmark.py 10 30 60 120 344
uv run --script tests/motion/benchmark.py --fps 1 3600
```

## Scenes

| Scene | Duration | Design size | Example |
| --- | --- | --- | --- |
| [chart](fixtures/chart/Scene.jsx) | 4 s | Responsive | Animated bars with editable title and accent color |
| [prompt](fixtures/prompt/Scene.jsx) | 16 s | 1920 × 1020 | Typed prompt, moving labels, layered print and product photo |
| [design](fixtures/design/Scene.jsx) | 16 s | 1920 × 1020 | Three screens, cursors, comments and focus blur |
| [commit](fixtures/commit/Scene.jsx) | 16 s | 1920 × 1020 | Animated snapshots, history scrubbing and restore |
| [build](fixtures/build/Scene.jsx) | 16 s | 1920 × 1020 | Annotations, measurements and code tied to a component |
| [publish](fixtures/publish/Scene.jsx) | 16 s | 1920 × 1020 | Text wrapping and responsive layouts across device widths |
| [lesson](fixtures/lesson/Scene.jsx) | 30 s | 1600 × 900 | Excerpts from Pen and Import/Export with zoom and timed callouts |
| [planet](fixtures/planet/Scene.jsx) | 39.16 s | 1080 × 1920 | Screen details, animated SVG layers and particle lettering |
| [speedart](fixtures/speedart/Scene.jsx) | 40.2 s | 1080 × 1920 | Freeze, retiming, camera cuts and picture-in-picture |
| [draw](fixtures/draw/Scene.jsx) | 16 s | 1920 × 1020 | Stroke drawing and masked fills with a [CC0 fox](https://openclipart.org/detail/352970/cartoon-fox) |

## Editor tabs in a disposable project

1. Create a scene with 100 files, including two files named Caption.jsx in
   different folders and a long filename. Open them from the tree. At 740
   and 1280 pixels wide, check the selected tab is visible, its cross fits,
   and the wheel and tab arrows reach both ends.
2. Edit both Caption files. Switch tabs and undo, then redo. Only the active
   document should change. Close an edited tab and cancel, then discard it.
   Save the other tab on close. Reopen both files and verify their contents.
3. Close all tabs and reopen Scene.jsx from the tree. Verify the composition
   remains intact. Closing the window with changes must offer save, discard
   and cancel. Saving without rendering keeps the bin unchanged.
4. Edit two files and use MCP to change the second file. Saving all must
   preserve both local drafts and leave the first project file untouched.
   Reload only the conflicting file and save again.

## Project Bin media

1. Import two local MP4 clips and one PNG. Include a video larger than the
   scene source limit. Open a new scene, link the video as dancer and check
   the preview, timeline scrub and playback. Check that its UUID and alias
   survive saving and reopening the project.
2. Select the video in the preview, replace it with the shorter video and
   inspect its final frame. The source code should stay unchanged. Drag the
   PNG into Motion, insert it into a JSX group and render both layers.
3. Duplicate the scene. Use motion_assets, motion_attach_asset and
   motion_replace_asset to edit just the copy. Reject an outdated UUID and
   incompatible type. Delete an input from the bin in the disposable project
   and replace the missing link with an existing clip.
4. Check the compact and desktop layouts with both themes. Check that
   unlinking never removes the original. Inspect the source export for the
   link manifest and verify that original media bytes are absent.

## Agent checks in a disposable project

Use the Motion quick action in an empty chat. Verify that the intro request
is editable, the thread remains empty and the dedicated mode stays off.
Open that mode separately from Commands to see its guides.

1. Create a composition, write a title and use `motion_frames` before rendering.
2. Duplicate it without a new name. Verify that `motion_scenes` shows two IDs.
3. Change only the copy using the revision from `motion_read`. Request
   frames from each ID and compare the text. Delete the unused copy.
4. Call `motion_render(scene_id, position=0)`. Wait for the matching job to finish.
   Check `timeline.position`, `timeline.track` and `timeline.clip_id`, then inspect
   `render_frame(frame=timeline.preview_frame)`. The clip should be visible.
5. Change the title and render again. The clip ID and start stay the same,
   and `timeline.inserted` is false. Calling `motion_delete` for the scene ID
   must leave the linked clip and source intact.
6. Duplicate the composition and render with `add_to_timeline=false`. The new
   clip should be selected in the bin and the timeline should stay unchanged.
   Render the copy at frame 0 with placement enabled.
   Verify the copy appears above the original and undo its placement.

With the Glaxnimate producer enabled, use `import_media` on the absolute
path to [lottie-circle.json](fixtures/lottie-circle.json). Insert the returned
bin ID at frame 0 of a free video track with `insert_clip`. In a 25 fps
project, `render_frame` should show the green circle on the left at frame 3
and on the right at frame 42. This tests Lottie import independently of
the React engine.
