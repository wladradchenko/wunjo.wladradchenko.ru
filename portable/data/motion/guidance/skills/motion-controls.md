---
name: motion-controls
description: Make scene properties editable by clicking objects in the preview.
---

Separate geometry, timing and editable content. Keep data.json small. Import it into Scene.jsx. For an existing composition inspect both data.json and controls.json before changing their keys. Preserve unrelated keys. A simple text or colour edit usually needs just motion_read and motion_write on data.json.

```jsx
import data from './data.json'
import {Group} from 'wunjo'
import {Label} from 'wunjo/ui'
export default function Scene({width,height}) {
  return <Group id="heading" x={width/2} y={height/2}>
    <Label center size={height*.1} limit={width*.86} fill={data.ink}>{data.headline}</Label>
  </Group>
}
```

For this example write data.json as
`{"headline":"First light","ink":"#128a67"}`
and controls.json as
`{"heading":{"label":"Title","fields":["headline","ink"],"time":1}}`.

The key matches the Group id or raw data-element. Use short stable IDs independent of user-visible strings. Fields are top-level strings or finite numbers. Keep arrays and nested structures in source. The optional time is in seconds, within motion.json duration, when the object is visible. Keep the ID on a shape with visible pixels. A later opaque object can cover it.

Write dependencies before the entry point, use a fresh revision per file and preview after all writes. Check motion_status for the expected element at that frame, its normalized bounds and any unintended overlaps. Recheck long text after edits.
