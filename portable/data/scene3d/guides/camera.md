## Camera

Destructure one camera function in scene(). Call once per frame. Use shot(subjects,options) after drawing the subjects. Pass a world XYZ, a drawn key, {at:XYZ or key,radius:metres,name}, or an array of these. Keys track node origins, including parent transforms. Spheres, boxes and cylinders get bounding radii. For a whole actor use solved head, hip and feet with radii. For a close-up include just the important parts.

- Choose offset:[0,0,4] relative to the action, eye:[x,y,z] in world space, or orbit:[yaw,pitch,distance] (degrees, metres, yaw 0 from +Z, 90 from +X). Animate distance for a dolly, fov for optical zoom. Vertical fov=45 (1..175), roll=0. Standalone GLB keeps only the first FOV.
- target overrides the average aim point. screen:[.5,.5] places it in the frame, measured from top left. fit:true pulls back as needed to keep the subjects within margin=.06 of each edge in any aspect. Use fit:false to allow cropping.
- lag is follow half-life in seconds. handheld is repeatable drift (try .006). Both default to zero. blockers:[...] checks sight lines to subject centres against explicit bounding spheres. Inspect camera_warnings for blocked or outside_margin frames and check the board for other occlusions.
- cuts([[0,subjects,options],[frame,subjects,options],...]) switches views on increasing integer frames and resets lag. It bakes a single camera track.

```js
function scene({t,frames,sphere,cuts}) {
    sphere('ball',[4*t-2,.5,0],[1,1,1],'#ff8230',{name:'Ball'})
    cuts([[0,'ball',{orbit:[-30+60*t,12,4-2*t],lag:.06}],
          [Math.ceil(frames*.6),'ball',{offset:[1,.3,2],screen:[.36,.5],handheld:.005}]])
}
```

For manual control use camera(eye,target=[0,1,0],verticalFov=45,roll=0) or cameraPath([[time,eye,target,fov,roll],...],t) with consistent columns and increasing times. Stay on one side of the action axis, tighten on impact, show the reaction.
