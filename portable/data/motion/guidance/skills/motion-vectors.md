---
name: motion-vectors
description: Build charts, icons, paths, masks and gradients with native SVG.
---

For a chart compute a common scale from the entire dataset. Handle empty and all-zero series explicitly. For signed data, map zero to its own baseline. Anchor each bar to that baseline as it grows. Reserve a label band and stagger entrances in seconds. Store the numbers once in data.json and use those same values to generate labels. Keep a readable hold after the last bar settles.

Use a stable Group id for the chart and separate IDs for independently selectable parts. SVG definition ids identify paint servers, not editable objects. Make them unique across repeated components. A region behind white text on a photo can darken progressively.

```jsx
export default function Scene({width,height}) {
  return <g>
    <defs>
      <linearGradient id="shade" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="40%" stopColor="black" stopOpacity="0"/>
        <stop offset="100%" stopColor="black" stopOpacity=".75"/>
      </linearGradient>
    </defs>
    <rect width={width} height={height} fill="url(#shade)"/>
  </g>
}
```

Place the gradient after the image and before the title. For a stroked reveal, pass Path from wunjo the actual path length, fill="none", a stroke and draw={progress}. For a line use Math.hypot(dx,dy). For complex paths use a supplied length or reveal with clipPath. Blur from wunjo takes a unique name and radius 0–32. Use it on a duplicate behind the sharp original for a glow.
