---
name: motion-type
description: Fit animated text, highlights and lower thirds to the frame.
---

Plan line breaks for the final string before revealing individual words. Set a width budget in design coordinates and keep a margin near every edge. Measure with the same size, weight and spacing used to draw the text. The bundled Inter advances are estimates for Latin and Cyrillic. Check actual pixels for other scripts, mixed weights and long names.

```jsx
import {Label, measure} from 'wunjo/ui'
export default function Scene({width, height, frame, fps}) {
  const title = "In focus"
  const size = Math.min(height*.1, width*.8/measure(title,1,700))
  const w = measure(title,size,700)
  const t = ease(tween(frame,0,fps*.4))
  return <g data-element="title" transform={`translate(${(width-w)/2} ${height*.76})`}>
    <rect x={-size*.3} y={-size*.68} width={(w+size*.6)*t}
      height={size*1.36} rx={size*.2} fill="#102339"/>
    <Label size={size} weight={700} fill="white" opacity={t}>{title}</Label>
  </g>
}
```

Label uses y as the vertical centre. SVG text uses a baseline. For a highlighted phrase, position its rect and text in the same group. Give the rect a few pixels of padding and paint it first. Keep spaces in the advance calculation. Use wrap(string,width,size,weight) from wunjo/ui for paragraphs. A long unbroken word needs a smaller size or an explicit break. Draw check marks and logos with paths when font coverage varies.
