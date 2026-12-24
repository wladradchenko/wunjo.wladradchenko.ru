---
name: motion-media
description: Link Project Bin media, replace photos or videos and plan overlays with tracking and masks.
---

## Project Bin

Call motion_assets(scene_id) for aliases, source names, UUIDs and missing links.
Use include_bin=true to list eligible local originals. Use render_bin_frame
to identify a candidate when available. Ask which clip to use if ambiguous.
Reuse the bin_id if the supplied image or video is already in the bin.
Otherwise call import_media(file_paths=[path]) with the exact supplied path.
If it is inaccessible, ask for the file or a corrected path. Do not search
for a similar file.

Call motion_attach_asset(scene_id, bin_id, alias="dancer"). Use its exact src in
JSX, for example `<Video src="asset://dancer" time={frame/fps} width={width} height={height}/>`.
Use Picture for stills. The editor uses the alias as the selectable element ID
unless you set an explicit id. Keep the default for replacement in Parameters.
Attaching via MCP only links the media. Use motion_write for the layout.
Images are PNG/JPEG. Videos are MP4/M4V/MOV. The source starts at time zero.
Use constant frame rate and hold the final frame for a short replacement.
Audio stays on the timeline. Preview near both ends with motion_frames.

To replace a source, use motion_replace_asset(scene_id, alias, bin_id,
expected_uuid=old_link_uuid) with the old uuid from motion_assets and a new
bin_id of the same kind. This also repairs a missing link. On conflict inspect
the current link again. Never replace the original Project Bin clip just to
change one composition. Do not send file paths or base64 to motion_write.

## Using a range of a video

Use Sequence for the time on the composition and Video.time for the time
in the original. A cut on the editor timeline is separate. For example,
to show source seconds 3 through 5 beginning at composition second 1,
import Sequence and Video from 'wunjo' and use this inside the scene.

    <Sequence frame={frame} start={Math.round(fps)} duration={Math.round(2*fps)}>
      {local => <Video src="asset://dancer" time={3 + local/fps} width={width} height={height}/>}
    </Sequence>

The layer disappears at the end of the range. Set the composition length
separately in motion.json. If the user wants adjustable in and out points,
expose them as numeric seconds in data.json and controls.json for the alias.
Validate the range against the linked clip after replacement.

## Tracking and object masks

For simple overlays leave the footage on the timeline and render transparent
graphics above it. A linked source reads the original file without timeline
effects, cuts, Object Mask or Motion Tracker data. Wunjo Make has Motion Tracker
and Object Mask (SAM 2) in the editor. Check availability and the tools actually
exposed by the current profile before offering automation. Motion tools do not
extract trajectories or segment people. For a graphic behind a person, keep
the background below it and an aligned masked foreground above it. Confirm
the mask exists first. If unavailable, explain which step needs the editor.
For known coordinates, use track from 'wunjo/ui' with frame,x,y keyframes.
It interpolates positions. Never claim automatic tracking from interpolation.
Check the assembled timeline with render_frame when available.

## Existing embedded sources

Older scenes can already contain media/*.json. Reuse their relative paths
without reading their encoded payloads into chat. This example uses one such photo.

```jsx
import {Crop, Picture} from 'wunjo'
export default function Scene({width,height,frame,fps}) {
  const zoom = 1 + .15*ease(tween(frame,0,fps*2))
  const w = width/zoom, h = height/zoom
  return <Crop name="cropOne" width={width} height={height}
    view={[(width-w)/2,(height-h)/2,w,h]}>
    <Picture src="media/photo.json" width={width} height={height} fit="cover"/>
  </Crop>
}
```

Use contain to preserve the entire picture. Crop view coordinates refer to the design space inside the crop. For Video pass time in source seconds. Use Math.max(0,(frame-start)/fps) for playback from a cue, multiply by a speed factor for retiming, or hold a constant time for a freeze. Stay within source duration. Inspect the crop at both ends of the zoom. Keep audio on the editor timeline.
