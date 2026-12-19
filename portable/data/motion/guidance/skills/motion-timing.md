---
name: motion-timing
description: Time layers, chain shots and animate transitions using the project frame rate.
---

Get fps from motion_scenes(). Compute cut points once in frames with Math.round(seconds * fps). Use local frames to make components reusable. A Sequence is active from start inclusive to start + duration exclusive. Its callback receives the local frame. Pass that value to child animations. With a static child you must pass time yourself.

```jsx
import {Group, Sequence, spring} from 'wunjo'
export default function Scene({frame, fps, width, height}) {
  const start = Math.round(.3 * fps)
  return <Sequence frame={frame} start={start} duration={Math.round(2 * fps)}>
    {local => {
      const k = spring(local, fps, {damping: 17, stiffness: 145})
      return <Group id="badge" x={width/2} y={height/2} scale={k}>
        <circle r={height*.15} fill="#16b878"/>
      </Group>
    }}
  </Sequence>
}
```

tween(frame, start, end) clamps to [0,1]. Pass it through ease or a bezier curve. Spring motion can overshoot. Clamp it for opacity and reveal lengths. Stagger repeated items with local - index * step. Compute each frame directly without timers, random values or state carried across renders.

For two shots inside one clip, start B at A's end minus the overlap. Keep A fully opaque underneath and fade B in for opaque backgrounds. For a wipe, reveal B with a clip path. An overlay across the cut leaves total time unchanged. Preview the frame before the transition, its middle, and the first frame after it. Separate clips need distinct scene IDs.
