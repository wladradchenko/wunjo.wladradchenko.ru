// SPDX-License-Identifier: GPL-3.0-only
// Smooth continuous paths with timed keys. Tangents vanish at extrema so the
// camera never overshoots a near shot. Keys may hold scalars or vectors.
function curve(keys,t) {
    if(!keys.length) throw Error('A path needs at least one key')
    if(t<=keys[0][0]) return keys[0][1]
    for(let i=1;i<keys.length;i++) {
        const [a,start]=keys[i-1], [b,end]=keys[i]
        if(b<=a) throw Error('Path times must increase')
        if(t>b) continue
        const u=(t-a)/(b-a)
        const component=j=>{
            const value=k=>j===null?keys[k][1]:keys[k][1][j]
            const slope=k=>(value(k+1)-value(k))/(keys[k+1][0]-keys[k][0])
            const speed=k=>{
                if(k===0 || k===keys.length-1) return 0
                const l=slope(k-1),r=slope(k)
                return l*r<=0?0:2*l*r/(l+r)
            }
            return mix(value(i-1),value(i),u*u*(3-2*u))+
                (b-a)*u*(1-u)*((1-u)*speed(i-1)-u*speed(i))
        }
        return Array.isArray(start)?start.map((_,j)=>component(j)):component(null)
    }
    return keys[keys.length-1][1]
}

// A foot stays planted before takeoff and after landing. Supply world points.
function steps(initial,moves,t) {
    let p=initial
    for(const [start,end,next,lift=.09] of moves) {
        if(t<start) break
        if(t<end) return arc(p,next,smooth(start,end,t),lift)
        p=next
    }
    return p
}

function pulse(t,start,peak,release,end) {
    return smooth(start,peak,t)*(1-smooth(release,end,t))
}

// Opt in via scene({ease,...}). Keep common names out of the global scope so
// existing shots can still declare their own ease, spring, chain, etc.
const stageMotion=(()=>{
    function nonnegative(x,name) {
        if(!Number.isFinite(x)||x<0) throw Error(name+' must be finite and nonnegative')
        return x
    }
    function addScaled(a,b,k) {
        if(Number.isFinite(a)&&Number.isFinite(b)) return a+k*b
        if(!Array.isArray(a)||!Array.isArray(b)||!a.length||a.length!==b.length||
           !a.every(Number.isFinite)||!b.every(Number.isFinite))
            throw Error('Expected two numbers or matching numeric vectors')
        return a.map((x,i)=>x+k*b[i])
    }

    // Invert the time coordinate of a cubic with endpoints (0,0) and (1,1).
    function bezier(t,handles) {
        if(handles===undefined) return t*t*(3-2*t)
        if(!Array.isArray(handles)||handles.length!==4||!handles.every(Number.isFinite)||
           handles[0]<0||handles[0]>1||handles[2]<0||handles[2]>1)
            throw Error('Bezier needs [x1,y1,x2,y2] with x in 0..1')
        const [x1,y1,x2,y2]=handles
        const cubic=(s,a,b)=>s*(3*(1-s)*((1-s)*a+s*b)+s*s)
        let lo=0,hi=1
        for(let i=0;i<30;i++) {
            const s=(lo+hi)/2
            if(cubic(s,x1,x2)<t) lo=s
            else hi=s
        }
        return cubic((lo+hi)/2,y1,y2)
    }

    function ease(t,kind='sine',direction='auto',shape) {
        if(!Number.isFinite(t)) throw Error('Expected finite ease progress')
        t=clamp(t)
        if(kind==='constant') return t===1?1:0
        if(kind==='linear') return t
        if(kind==='bezier') return t===0||t===1?t:bezier(t,shape)
        if(kind==='sine'&&direction==='inOut') return (1-Math.cos(Math.PI*t))/2
        if(direction==='auto') direction=['back','bounce','elastic'].includes(kind)?'out':'in'
        if(!['in','out','inOut'].includes(direction)) throw Error('Use in, out, inOut or auto')
        // Express each shape as an accelerating curve, then reflect as needed.
        function rise(x) {
            switch(kind) {
            case 'sine': return 1-Math.cos(Math.PI*x/2)
            case 'quad': return x*x
            case 'cubic': return x**3
            case 'quart': return x**4
            case 'quint': return x**5
            case 'expo': return (2**(10*x)-1)/1023
            case 'circ': return 1-Math.sqrt(1-x*x)
            case 'back': {
                const amount=nonnegative(shape??1.70158,'Overshoot')*(direction==='inOut'?1.525:1)
                return x*x*(x-amount*(1-x))
            }
            case 'bounce': {
                // Successive rebounds halve the speed and quarter the height.
                const u=(1-x)*2.75
                const d=u<1?u:u<2?u-1.5:u<2.5?u-2.25:u-2.625
                return (u<1 ? 1 : u<2 ? .25 : u<2.5 ? .0625 : .015625)-d*d
            }
            case 'elastic': {
                const period=shape??.3
                if(!Number.isFinite(period)||period<=0) throw Error('Elastic period must be positive')
                return 2**(10*(x-1))*Math.cos(2*Math.PI*(1-x)/period)
            }
            default: throw Error('Unknown ease curve: '+kind)
            }
        }
        const v=direction==='in'?rise(t):direction==='out'?1-rise(1-t):
            t<.5?rise(t*2)/2:1-rise(2-2*t)/2
        return t===0||t===1?t:v
    }

    // Closed-form damped oscillator starting at rest. No frame history or
    // integration step, so changing the sample rate preserves the trajectory.
    function spring(from,to,elapsed,hz=2,damping=.5) {
        if(!Number.isFinite(elapsed)||!Number.isFinite(hz)||hz<=0) throw Error('Expected finite time and positive spring frequency')
        nonnegative(damping,'Damping')
        const x=2*Math.PI*hz*Math.max(0,elapsed)
        let residual
        if(damping<1) {
            const w=Math.sqrt(1-damping*damping)
            residual=Math.exp(-damping*x)*(Math.cos(w*x)+damping*Math.sin(w*x)/w)
        } else if(damping===1) {
            residual=(1+x)*Math.exp(-x)
        } else {
            const fast=damping+Math.sqrt(damping*damping-1),slow=1/fast
            residual=(fast*Math.exp(-slow*x)-slow*Math.exp(-fast*x))/(fast-slow)
        }
        return addScaled(from,addScaled(to,from,-1),1-residual)
    }

    function inertia(start,velocity,elapsed,drag=4) {
        if(!Number.isFinite(elapsed)) throw Error('Expected finite inertia time')
        nonnegative(drag,'Drag')
        const t=Math.max(0,elapsed)
        return addScaled(start,velocity,drag===0?t:-Math.expm1(-drag*t)/drag)
    }

    function follow(track,t,delay) {
        nonnegative(delay,'Delay')
        if(!Number.isFinite(t)) throw Error('Expected finite follow time')
        if(typeof track==='function') return track(t-delay)
        if(!Array.isArray(track)) throw Error('Expected a function or timed keys')
        return curve(track,t-delay)
    }

    // Delay successive XYZ samples, projecting long links onto a sphere
    // about the previous point. Shorter links are free to compress.
    function chain(track,t,count,delay,maxLength=Infinity) {
        if(!Number.isInteger(count)||count<1||count>4096) throw Error('Chain needs 1..4096 points')
        if(!(maxLength>=0)||typeof maxLength!=='number') throw Error('Expected nonnegative chain length')
        nonnegative(delay,'Delay')
        const points=[]
        for(let i=0;i<count;i++) {
            const p=follow(track,t,i*delay)
            if(!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite)) throw Error('Chain needs XYZ points')
            if(i && maxLength!==Infinity) {
                const prev=points[i-1],delta=sub(p,prev),length=Math.hypot(...delta)
                if(length>maxLength) {
                    points.push(add(prev,mul(delta,maxLength/length)))
                    continue
                }
            }
            points.push(p.slice())
        }
        return points
    }
    return {ease,spring,inertia,follow,chain}
})()

// Reach the surface of a moving object, leaving a radius for the end effector.
function touch(target,from,distance) {
    return add(target,mul(unit(sub(from,target)),distance))
}

// Inverse body transform for planted feet, handoffs, props and contact poses.
function stageRig(at,o) {
    const detailed=o.style==='sport'||o.style==='boxer'
    const scale=(o.height??1.9)/1.9
    if(!(scale>0)) throw Error('Actor height must be positive')
    const a=(o.yaw||0)*rad,c=Math.cos(a),s=Math.sin(a)
    const world=([x,y,z])=>add(at,mul([x*c+z*s,y,z*c-x*s],scale))
    const local=p=>{
        const [x,y,z]=mul(sub(p,at),1/scale)
        return [x*c-z*s,y,z*c+x*s]
    }
    const target=(key,fallback)=>o.targets?.[key]?local(o.targets[key]):o[key]||fallback
    const {lean=0,duck=0,sway=0}=o
    const hip=[0,(detailed?.785:.94)-duck,0]
    const chest=[sway,(detailed?1.245:1.42)-duck,lean]
    const head=add(chest,[0,detailed?.285:.29,o.chin??(detailed?.093:lean*.35)])
    const pose={head:world(head),chest:world(chest),hip:world(hip)}
    return {scale,world,local,target,pose,hip,chest,head}
}

// Validate the solved pose, not just the requested IK target. A failed check
// aborts the pending edit through the same path as any invalid scene.
function stageContacts(frame,aspect) {
    const points=[]
    function contact(label,a,b,separation=0,tolerance=.025) {
        if(typeof label!=='string'||!label.trim()||!Number.isFinite(separation)||separation<0||
           !Number.isFinite(tolerance)||tolerance<0) throw Error('Invalid contact check')
        const delta=Math.hypot(...sub(a,b))-separation
        if(!Number.isFinite(delta) || Math.abs(delta)>tolerance)
            throw Error('Frame '+frame+' ['+label+']: '+(Math.abs(delta)*100).toFixed(1)+' cm '+
                (delta>0?'gap':'overlap')+'. Move the root or change timing, then recheck the solved positions.')
        points.push([label,mix(a,b,.5)])
    }
    function checkCamera(camera) {
        if(!points.length) return
        const [x,y,z,w]=camera.q,axis=[x,y,z]
        for(const [label,p] of points) {
            const v=sub(p,camera.at),d=cross(axis,v)
            const eye=add(sub(v,mul(d,2*w)),mul(cross(axis,d),2))
            const height=-eye[2]*Math.tan(camera.fov*rad/2)
            if(eye[2]>=-.01 || Math.abs(eye[1])>height || Math.abs(eye[0])>height*aspect)
                throw Error('Frame '+frame+' ['+label+']: contact outside camera view. Reframe the shot.')
        }
    }
    return {contact,checkCamera}
}
