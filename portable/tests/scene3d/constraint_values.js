// SPDX-License-Identifier: GPL-3.0-only
// Same test fixtures as constraint_reference.py. Compare evaluated
// directions, not quaternion signs, and use Blender's Z up for Track To.
function constraintValues(C) {
    const origin=[0,0,0], target=[3,4,5], rot=[20,30,40], scale=[2,3,4]
    const path=[[0,0,0],[0,2,0],[4,2,0]]
    const flatten=p=>[...p.at,...p.q,...p.scale]
    const direction=(q,axis)=>C.childOf(axis,{at:origin,q}).at
    const axes=q=>[...direction(q,[0,0,1]),...direction(q,[0,1,0])]
    const stretch=C.stretchTo(origin,target)
    const limb=C.ik(origin,[0,1.2,0],{lengths:[1,1],pole:[2,0,0]})
    return {
        COPY_LOCATION:C.copyLocation(origin,target),
        COPY_ROTATION:C.copyRotation(origin,rot),
        COPY_SCALE:C.copyScale([1,1,1],scale),
        COPY_TRANSFORMS:flatten(C.copyTransforms(origin,{at:target,rotation:rot,scale})),
        LIMIT_LOCATION:C.limitLocation([3,-2,1],[null,0],[2]),
        LIMIT_SCALE:C.limitScale([3,2,1],[null,null,2],[2]),
        LIMIT_ROTATION:C.limitRotation([25,10,-20],[0],[10]),
        LIMIT_DISTANCE:C.limitDistance([3,4,0],origin,{max:2}),
        MAINTAIN_VOLUME:C.maintainVolume([1,4,1]),
        TRANSFORM:[C.transform(target[0],[0,6],[0,4]),0,0],
        FLOOR:C.floor([2,-1,1],{offset:.25}),
        CHILD_OF:flatten(C.childOf([1,0,0],{at:[2,3,4],rotation:[0,0,90],scale:[2,2,2]})),
        PIVOT:flatten(C.pivot([2,0,0],[1,0,0],[0,0,90])),
        DAMPED_TRACK:axes(C.dampedTrack(origin,target)),
        TRACK_TO:axes(C.trackTo(origin,target,{worldUp:[0,0,1]})),
        LOCKED_TRACK:axes(C.lockedTrack(origin,target)),
        STRETCH_TO:[...direction(stretch.q,[0,1,0]),stretch.scale[1]],
        SHRINKWRAP:C.shrinkwrap([1.5,1,2],{vertices:[origin,[2,0,0],[0,2,0]],indices:[0,1,2]}),
        FOLLOW_PATH:C.followPath(path,.75),
        CLAMP_TO:C.clampTo([1,0,0],path),
        IK:[...limb.joint,...limb.end],
        SPLINE_IK:C.splineIK([origin,[0,1,0],[1,1,0]],2,{samples:1}).slice(1).flat()
    }
}
