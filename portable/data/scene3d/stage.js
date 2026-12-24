// SPDX-License-Identifier: GPL-3.0-only
// Plain JavaScript in a separate QuickJS process. Right-handed, Y up, metres.
const add=(a,b)=>a.map((v,i)=>v+b[i]), sub=(a,b)=>a.map((v,i)=>v-b[i])
const mul=(a,k)=>a.map(v=>v*k), dot=(a,b)=>a.reduce((n,x,i)=>n+x*b[i],0)
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
const unit=a=>mul(a,1/(Math.hypot(...a)||1))
const clamp=x=>Math.max(0,Math.min(1,x))
const mix=(a,b,k)=>Array.isArray(a)?add(a,mul(sub(b,a),k)):a+(b-a)*k
function smooth(a,b,x) {
    const u=clamp((x-a)/(b-a))
    return u*u*(3-2*u)
}
function path(keys,t,ease=false) {
    for(let i=1;i<keys.length;i++) {
        const [a,p]=keys[i-1], [b,q]=keys[i]
        if(t<=b) return mix(p,q,ease?smooth(a,b,t):clamp((t-a)/(b-a)))
    }
    return keys[keys.length-1][1]
}
function arc(a,b,t,height=1) {
    const k=clamp(t)
    return add(mix(a,b,k),[0,4*height*k*(1-k),0])
}
const rad=Math.PI/180
function quaternion([x,y,z]) {
    const [a,b,c]=[x,y,z].map(v=>Math.sin(v*rad/2))
    const [d,e,f]=[x,y,z].map(v=>Math.cos(v*rad/2))
    return [a*e*f-d*b*c,d*b*f+a*e*c,d*e*c-a*b*f,d*e*f+a*b*c]
}
function aim([x,y,z],roll) {
    // Camera local -Z points towards target. Roll is local to the camera.
    const a=Math.atan2(y,Math.hypot(x,z))/2,b=Math.atan2(-x,-z)/2,c=roll*rad/2
    const [i,j,k]=[a,b,c].map(Math.sin), [u,v,w]=[a,b,c].map(Math.cos)
    return [v*i*w+j*u*k,j*u*w-v*i*k,v*u*k-j*i*w,v*u*w+j*i*k]
}
const stageReach=new Map()
function sample(frame,fps,frames,params,aspect=16/9) {
    const {contact,checkCamera}=stageContacts(frame,aspect)
    const nodes=[]
    function put(kind,id,at,size,color,options={}) {
        const {name=id,parent='',owner=id,rotation=[0,0,0],q=quaternion(rotation)}=options
        const {roughness=.7,metal=0,glow=0}=options
        nodes.push({kind,id,name,parent,owner,at,size,q,color,surface:[roughness,metal,glow]})
    }
    const shape=kind=>(id,at,size,color,options)=>put(kind,id,at,size,color,options)
    const sphere=shape('sphere'),box=shape('box'),cylinder=shape('cylinder')
    const group=(id,at,options={})=>put('group',id,at,options.scale||[1,1,1],null,options)
    function camera(at,target=[0,1,0],fov=45,roll=0) {
        put('camera','$camera',at,[1,1,1],null,{name:'Camera',q:aim(sub(target,at),roll)})
        nodes[nodes.length-1].fov=fov
    }
    function light(id,at,o={}) {
        const {type='point',target=[0,0,0],color='#ffffff',intensity=1,range=0,angle=35}=o
        put('light',id,at,[1,1,1],null,{...o,q:aim(sub(target,at),0)})
        nodes[nodes.length-1].light=[type,color,intensity,range,angle]
    }
    function link(id,a,b,radius,color,options={}) {
        const v=sub(b,a),d=unit(v)
        const q=d[1]<-.9999999?[1,0,0,0]:unit([d[2],0,-d[0],1+d[1]])
        cylinder(id,mix(a,b,.5),[radius*2,Math.max(.0001,Math.hypot(...v)),radius*2],color,{...options,q})
    }
    function actor(id,at,o={}) {
        const pose=drawActor(id,at,o)
        const rig=stageRig(at,o)
        for(const limb of ['leftFoot','rightFoot','leftHand','rightHand']) {
            const target=o.targets?.[limb] || (o[limb] && rig.world(o[limb]))
            if(!target) continue
            const gap=Math.hypot(...sub(target,pose[limb]))
            const key=id+'/'+limb
            if(gap>.025 && gap>(stageReach.get(key)?.gap||0))
                stageReach.set(key,{key,frame,gap})
        }
        return pose
    }
    function drawActor(id,at,o={}) {
        if(o.style==='sport' || o.style==='boxer') return stageFigure(api,id,at,o)
        const {name=id,yaw=0,color='#2678DB',stride=0,lean=0,duck=0,twist=0,gloves=false}=o
        const {target,pose,world,scale,hip,chest:spine,head}=stageRig(at,o)
        group(id,at,{name,rotation:[0,yaw,0],scale:[scale,scale,scale]})
        const part={parent:id,owner:id}, skin=o.skin||'#d99365'
        link(id+'/body',hip,spine,.185,color,part)
        if(o.targets || o.sway || o.chin !== undefined) {
            link(id+'/neck',spine,head,.079,skin,part)
            const axis=[.222*Math.cos(twist*rad),0,-.222*Math.sin(twist*rad)]
            link(id+'/shoulders',sub(spine,axis),add(spine,axis),.084,color,part)
            sphere(id+'/chest',spine,[.369,.185,.331],color,part)
            sphere(id+'/hip',hip,[.351,.185,.295],color,part)
        }
        sphere(id+'/head',head,[.32,.36,.32],skin,part)
        const [pitch,turn,bank]=o.look||[0,0,0]
        const view=[.14*Math.sin(turn*rad),.015-.14*Math.sin(pitch*rad),.14*Math.cos(turn*rad)*Math.cos(pitch*rad)]
        sphere(id+'/face',add(head,view),[.21,.06,.06],'#263141',{...part,rotation:[pitch,turn,bank]})
        for(const h of [-1,1]){
            const side=h<0?'right':'left', key=id+'/'+side
            const shoulder=add(spine,[h*.222*Math.cos(twist*rad),0,-h*.222*Math.sin(twist*rad)])
            function limb(label,a,end,bend,r,length,tint) {
                const [mid,b]=stageJoint(a,end,bend,length)
                link(key+label+'A',a,mid,r,tint,part)
                sphere(key+label+'Joint',mid,[2*r,2*r,2*r],tint,part)
                link(key+label+'B',mid,b,.88*r,tint,part)
                return b
            }
            const hand=limb('Arm',shoulder,target(side+'Hand',[h*.28,.91-duck,.1-h*.31*stride]),[h*.35,-1,-.5],.066,.35,skin)
            const foot=limb('Leg',add(hip,[h*.12,0,0]),target(side+'Foot',[h*.18,.1,h*.36*stride]),[h*.1,0,1],.085,.48,'#27314c')
            pose[side+'Hand']=world(hand)
            pose[side+'Foot']=world(foot)
            sphere(key+'Hand',hand,gloves?[.25,.25,.27]:[.14,.15,.14],gloves?color:skin,part)
            box(key+'Foot',add(foot,[0,-.024,.05]),[.19,.15,.32],color,part)
        }
        return pose
    }
    const api={frame,fps,frames,time:frame/fps,t:frame/Math.max(1,frames-1),params,
        box,sphere,cylinder,group,link,actor,camera,light,contact,aspect,...stageMotion,...stageMath,fcurve:stageFCurve,...stageShapes(put,frame)}
    Object.defineProperty(api,"constraints",{enumerable:true,get:()=>stageConstraints(frame)})
    api.landmarks=(at,o={})=>stageRig(at,o).pose
    api.cameraPath=(keys,u=api.t)=>{
        const channel=index=>curve(keys.map(row=>[row[0],row[index]]),u)
        camera(channel(1),channel(2),keys[0].length>3?channel(3):45,keys[0].length>4?channel(4):0)
    }
    api.arena=(id,o)=>stageArena(api,id,o)
    stageCamera(api,nodes)
    scene(api)
    if(!nodes.some(n=>n.kind==='camera')) camera([0,2,6])
    checkCamera(nodes.find(n=>n.kind==='camera'))
    return JSON.stringify(nodes)
}
