## Constraints

Use scene({constraints:C,...}). Compute values before drawing. Combine calls in desired order, using one coordinate space. Points are XYZ metres. A pose is a point or {at,rotation:[x,y,z],scale:[x,y,z]} with degrees and positive scale. Pose results {at,q,scale} use unit XYZW quaternions. Draw with group(key,p.at,p). Keep the GLB parent fixed. Prefer uniform parent scales for rotated children (no shear).

- C.childOf(local,parent) returns a composed pose, including rotated and scaled offsets. C.pivot(pose,center,rotation) rotates around a point.
- C.attach(key,initial,[[grabFrame,handA],[passFrame,handB],[releaseFrame,null]]) returns a pose. Call once every frame from 0 with the same key and schedule. Supply current parent poses on every call. It follows initial until grab, preserves the current offset at each switch and freezes on release. Bring hands together first. Use solved wrist XYZ for translation only or supply a pose with rotation. For a throw use the release pose as the start of a separate trajectory.
- C.ik(start,target,{lengths:[a,b],pole:worldPoint}) returns {joint,end,gap} for a two-link limb. Draw start to joint and joint to end with link(). The pole picks the bend side. End clamps to reach and gap is the remaining error in metres.
- C.dampedTrack(at,target,forward='Z',baseQ) returns q via shortest swing. C.trackTo(at,target,{forward:'Z',up:'Y',worldUp:[0,1,0]}) controls roll. C.lockedTrack(at,target,{forward:'Z',lock:'Y',base:q}) turns around one local axis. Signed axes allowed e.g. '-Z'. Pass {q} to a shape or group.
- C.stretchTo(a,b,{rest:1,volume:false}) returns a centred pose for a Y-aligned part of original length rest.
- C.copyLocation(a,b,axes='XYZ'), copyRotation and copyScale replace selected components of XYZ a with b (Euler degrees for rotation). C.copyTransforms(a,b,'LRS') copies selected pose channels.
- C.limitLocation(v,min,max), limitRotation and limitScale clamp XYZ components independently (null for unbounded). C.limitDistance(point,anchor,{min:0,max:1,direction:[1,0,0]}) returns a corrected point. Direction resolves coincident points.
- C.floor(point,{origin:[0,0,0],normal:[0,1,0],offset:0}) projects only points below the plane. Include the foot radius in offset. C.maintainVolume(scale,freeAxis='Y',volume=1) preserves the selected scale and adjusts the other two.
- C.transform(x,[inMin,inMax],[outMin,outMax],extrapolate=false) remaps a scalar or XYZ with matching bounds.

```js
function scene({constraints:C,frame,frames,group,sphere,box,camera}) {
    const grab=Math.floor(frames*.2),pass=Math.floor(frames*.5),drop=Math.floor(frames*.8)
    const a=[-1+smooth(grab,pass,frame),1,.15], b=[smooth(pass,drop,frame),1,-.15]
    sphere('left',a,[.3,.3,.3],'#559deb')
    sphere('right',b,[.3,.3,.3],'#e74333')
    const p=C.attach('parcel',[-1,1.24,0],[[grab,a],[pass,b],[drop,null]])
    group('parcel',p.at,p)
    box('gift',[0,0,0],[.3,.2,.3],'#d78a32',{parent:'parcel'})
    camera([0,1,4],[0,1,0])
}
```
