## Interaction

Stage collisions explicitly. For every intended touch, hit or handoff call contact(label,actualPointA,actualPointB,expectedSeparation=0,tolerance=.025) on the impact frames. Use solved world points, including actor return values after IK. Use the sum of radii for centres or zero for matching surfaces. Global touch(centre,from,radiusSum) gives a target facing the approaching object.

```js
function scene({frame,frames,sphere,contact,camera}) {
    const hit=Math.floor(frames/2), t=.5+(frame-hit)/frames
    const a=[-.25-Math.max(0,1-2*t),.25,0]
    const b=[.25+Math.max(0,2*t-1),.25,0]
    sphere('a',a,[.5,.5,.5],'#ec8125',{name:'Cue ball'})
    sphere('b',b,[.5,.5,.5],'#2c79ca',{name:'Target'})
    if(frame===hit) contact('transfer',a,b,.5)
    camera([0,1,5],[0,.25,0])
}
```

Gaps, overlaps or a contact midpoint outside the camera reject the edit with its frame. Check occlusion and timing visually. Make deliberate misses clear. For a handoff use a shared target and attach the prop to the solved receiving hand. For strikes shift hips and turn shoulders, then withdraw as the target recoils. Check scene3d_write reach_warnings for clipped targets over .025 m, including recovery. Move the root closer or change timing and retry.
