---
name: motion-media
description: Place embedded pictures and video, crop, zoom and retime footage.
---

Inspect motion_scenes(scene_id) for embedded assets. Reuse the exact relative path. Sources are virtual JSON documents. They contain mime and base64, plus numeric fps for constant-frame-rate H.264 MP4. Supported still formats are image/png and image/jpeg. Media stays inside the project. Avoid reading base64 into chat. Never invent asset data or pass an external path or URL to JSX. If an asset is unavailable, ask for the needed source or compose a transparent overlay above the footage on the timeline.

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
