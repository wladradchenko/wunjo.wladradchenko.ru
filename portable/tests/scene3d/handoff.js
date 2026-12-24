// SPDX-License-Identifier: GPL-3.0-only
// Two independent arms exchange a payload. All geometry has a fixed parent.
function scene({constraints:C,frame,frames,t,group,link,cylinder,sphere,roundedBox,box,contact,camera}) {
    const at=f=>Math.round((frames-1)*f)
    const grab=at(.16), pass=at(.5), release=at(.84)
    const lift=smooth(grab,pass,frame), lower=smooth(pass,release,frame)
    const reach=smooth(0,grab,frame), wait=smooth(at(.25),pass,frame)
    const pull=smooth(pass,at(.75),frame), retreat=smooth(release,frames-1,frame)
    const left=[-1.4+lift-.43*(1-reach)-pull,.66+.8*lift+.62*(1-reach)-.29*pull,0]
    const right=[1.4-wait+lower+.43*retreat,1.17+.29*wait-.8*lower+.62*retreat,0]
    const steel='#203449', light='#d8e8ec', gold='#ffbf25'
    roundedBox('deck',[0,-.16,0],[8,.31,4],.12,'#394f65')
    for(let i=-6;i<=6;i++) box('groove'+i,[i*.5,0,0],[.012,.004,3.8],steel)
    const grips=[]
    for(const side of [-1,1]) {
        const key=side<0?'pickup':'delivery', paint=side<0?'#ff6331':'#09c4b4'
        const base=[2*side,.42,0], wrist=side<0?left:right
        const {joint,end,gap}=C.ik(base,wrist,{lengths:[1.24,1.12],pole:[2.3*side,2.8,0]})
        if(gap>.0001) throw Error('Arm cannot reach payload')
        const part={owner:key}
        group(key,[0,0,0])
        cylinder(key+'base',[2*side,.18,0],[.68,.36,.68],steel,part)
        cylinder(key+'stand',[side,.204,0],[.68,.41,.68],light,part)
        cylinder(key+'ring',[side,.39,0],[.7,.045,.7],paint,part)
        for(const [i,p] of [base,joint,end].entries()) {
            const r=i===2?.117:.21
            link(key+'hinge'+i,add(p,[0,0,-.18]),add(p,[0,0,.18]),r,steel,part)
            link(key+'plate'+i,add(p,[0,0,.18]),add(p,[0,0,.195]),r*.75,light,part)
            link(key+'pin'+i,add(p,[0,0,.195]),add(p,[0,0,.21]),r*.42,paint,part)
        }
        for(const [i,a,b] of [[0,base,joint],[1,joint,end]]) {
            const rod=C.stretchTo(a,b)
            roundedBox(key+'arm'+i,rod.at,[.255,i?1.12:1.24,.28],.06,paint,{...part,q:rod.q})
            link(key+'stripe'+i,add(mix(a,b,.25),[0,0,.14]),add(mix(a,b,.75),[0,0,.14]),.019,steel,part)
        }
        const cable=C.splineIK([base,add(joint,[.24*side,.27,-.18]),add(joint,[-.15*side,.29,-.18]),end],18)
        for(let i=1;i<cable.length;i++) link(key+'cable'+i,cable[i-1],cable[i],.035,steel,part)
        const pad=add(end,[-.155*side,0,0])
        grips.push(pad)
        link(key+'pad',end,pad,.15,paint,part)
    }
    const payload=C.attach('ball',[-1,.66,0],[[grab,grips[0]],[pass,grips[1]],[release,null]])
    if(frame>=grab&&frame<=pass) contact('left grip',grips[0],payload.at,.245,.0001)
    if(frame>=pass&&frame<=release) contact('right grip',grips[1],payload.at,.245,.0001)
    sphere('ball',payload.at,[.49,.49,.49],gold,{metal:.14,roughness:.3})
    camera([1.5-3*t,2.4-.65*Math.sin(Math.PI*t),5.58-1.57*Math.sin(Math.PI*t)],
           [payload.at[0]*.38,1+.24*Math.sin(Math.PI*t),0],40)
}
