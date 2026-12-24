## Paths and surfaces

Use scene({constraints:C,...}) with XYZ points in one space.
- C.followPath(points,t,{samples:1}) returns a position at a fraction of arc length, clamped to 0..1. samples=1 gives straight segments. Larger values sample a Catmull-Rom spline per segment. To orient a part, track a nearby point with C.dampedTrack().
- C.clampTo(point,points,{axis:'X',cyclic:false,samples:1}) maps the input coordinate along the signed axis from the control points' minimum to maximum onto path progress. Use cyclic to wrap.
- C.splineIK(points,segments,{samples:8}) returns joint positions including both ends. Supply a segment count or positive relative lengths. It fits the chain to the curve. Draw links between consecutive joints. Use for tails or flexible arms. A rigid two-link mechanism uses C.ik() instead.
- C.shrinkwrap(point,surface,{offset:0}) returns the nearest point on an immutable {vertices,indices} triangle mesh, offset along the face normal in winding order. Use flat triangle indices, at most 65535 vertices and 131072 triangles. Reuse the same surface object outside scene() to cache its search tree. Query in mesh-local space. This checks a point only.

```js
const ramp={vertices:[[-2,0,-1],[2,1,-1],[2,1,1],[-2,0,1]],indices:[0,2,1,0,3,2]}
function scene({constraints:C,t,mesh,link,camera}) {
    mesh('ramp',[0,0,0],ramp.vertices,ramp.indices,'#748595')
    const p=C.shrinkwrap([3*t-1.5,1,0],ramp,{offset:.07})
    const joints=C.splineIK([p,add(p,[.24,.5,0]),add(p,[.5*Math.sin(6*t),1,0])],10)
    for(let i=1;i<joints.length;i++) link('stem'+i,joints[i-1],joints[i],.065,'#69bf43')
    camera([0,1,5],[0,1,0])
}
```
