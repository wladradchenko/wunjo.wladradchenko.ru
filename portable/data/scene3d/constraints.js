// SPDX-License-Identifier: GPL-3.0-only
// World-space helpers for a sequential bake. Ordinary values in, ordinary
// values out. No Blender data structures or runtime dependency.
const stageConstraints=(()=>{
    const zero=[0,0,0], one=[1,1,1], identity=[0,0,0,1], eps=1e-10
    const length=v=>Math.hypot(...v)
    function vec(v,n=3) {
        if(!Array.isArray(v)||v.length!==n||!v.every(Number.isFinite)) throw Error('Expected '+n+' finite components')
        return v
    }
    function axis(name) {
        if(typeof name!=='string'||!/^[-+]?[XYZ]$/.test(name)) throw Error('Expected a signed X, Y or Z axis')
        const v=zero.slice()
        v['XYZ'.indexOf(name.slice(-1))]=name.startsWith('-')?-1:1
        return v
    }
    function normal(v) {
        if(length(v)<eps) throw Error('Expected non-zero direction')
        return unit(v)
    }
    const product=(a,b)=>a.map((x,i)=>x*b[i])
    const project=(v,n)=>sub(v,mul(n,dot(v,n)))
    const perpendicular=n=>unit(cross(n,Math.abs(n[0])<.9?[1,0,0]:[0,1,0]))
    const conjugate=([x,y,z,w])=>[-x,-y,-z,w]
    function compose(a,b) {
        const u=a.slice(0,3), v=b.slice(0,3)
        return unit([...add(add(mul(u,b[3]),mul(v,a[3])),cross(u,v)),a[3]*b[3]-dot(u,v)])
    }
    function rotate(q,p) {
        const a=q.slice(0,3), v=cross(a,p)
        return add(p,mul(add(mul(v,q[3]),cross(a,v)),2))
    }
    function turn(n,radians) {
        return [...mul(n,Math.sin(radians/2)),Math.cos(radians/2)]
    }
    function swing(a,b) {
        const d=dot(a,b)
        return d < -1+eps ? [...perpendicular(a),0] : unit([...cross(a,b),1+d])
    }
    function pose(value) {
        const {at,q,rotation=zero,scale=one}=Array.isArray(value)?{at:value}:value
        const s=vec(scale)
        if(s.some(x=>x<=0)) throw Error('Expected positive scale')
        return {at:vec(at),q:q===undefined?quaternion(vec(rotation)):normal(vec(q,4)),scale:s}
    }
    function copy(source,target,axes='XYZ') {
        vec(target)
        if(typeof axes!=='string'||!/^[XYZ]+$/.test(axes)) throw Error('Invalid copy axes')
        return vec(source).map((x,i)=>axes.includes('XYZ'[i])?target[i]:x)
    }
    function copyTransforms(source,target,channels='LRS') {
        const a=pose(source), b=pose(target)
        if(typeof channels!=='string'||!/^[LRS]+$/.test(channels)) throw Error('Invalid transform channels')
        return {at:(channels.includes('L')?b:a).at.slice(),q:(channels.includes('R')?b:a).q.slice(),
                scale:(channels.includes('S')?b:a).scale.slice()}
    }
    function limit(value,min=[],max=[]) {
        if(!Array.isArray(min)||!Array.isArray(max)) throw Error('Expected per-axis limits')
        return vec(value).map((x,i)=>{
            const lo=min[i],hi=max[i]
            if((lo!=null&&!Number.isFinite(lo))||(hi!=null&&!Number.isFinite(hi))||(lo!=null&&hi!=null&&lo>hi))
                throw Error('Invalid axis limits')
            return Math.min(hi??Infinity,Math.max(lo??-Infinity,x))
        })
    }
    function limitDistance(point,anchor,{min=0,max=Infinity,direction=[1,0,0]}={}) {
        if(!Number.isFinite(min)||min<0||!(max>=min)||typeof max!=='number') throw Error('Invalid distance range')
        const v=sub(vec(point),vec(anchor)),d=length(v)
        if(d>=min && d<=max) return point.slice()
        return add(anchor,mul(d<eps?normal(vec(direction)):unit(v),Math.min(max,Math.max(min,d))))
    }
    function floor(point,{origin=zero,normal:n=[0,1,0],offset=0}={}) {
        if(!Number.isFinite(offset)) throw Error('Invalid floor offset')
        n=normal(vec(n))
        return add(point,mul(n,Math.max(0,offset-dot(sub(vec(point),vec(origin)),n))))
    }
    function maintainVolume(scale,free='Y',volume=1) {
        const index=axis(free).findIndex(x=>x!==0)
        if(!(volume>0)||!Number.isFinite(volume)||vec(scale).some(x=>x<=0)) throw Error('Invalid volume or scale')
        const k=Math.sqrt(volume/(scale[0]*scale[1]*scale[2]))
        return scale.map((s,i)=>i===index?s:s*k)
    }
    // Map a channel, or all three channels, between independent ranges.
    function transform(value,from,to,extrapolate=false) {
        if(Array.isArray(value)) {
            vec(from[0]); vec(from[1]); vec(to[0]); vec(to[1])
            return vec(value).map((x,i)=>transform(x,[from[0][i],from[1][i]],[to[0][i],to[1][i]],extrapolate))
        }
        vec(from,2); vec(to,2)
        if(!Number.isFinite(value)||from[0]===from[1]) throw Error('Invalid transform input range')
        const t=(value-from[0])/(from[1]-from[0])
        return mix(to[0],to[1],extrapolate?t:clamp(t))
    }
    function dampedTrack(at,target,forward='Z',base=identity) {
        const q=normal(vec(base,4)), v=sub(vec(target),vec(at)), f=rotate(q,axis(forward))
        return length(v)<eps?q:compose(swing(f,unit(v)),q)
    }
    // Spin about one fixed axis to align the projected directions.
    function align(a,b,n) {
        const u=project(a,n), v=project(b,n)
        return length(u)<eps||length(v)<eps?identity.slice():turn(n,Math.atan2(dot(n,cross(u,v)),dot(u,v)))
    }
    function trackTo(at,target,{forward='Z',up='Y',worldUp=[0,1,0]}={}) {
        const v=sub(vec(target),vec(at)), f=axis(forward), u=axis(up)
        if(dot(f,u)) throw Error('Track and up axes must differ')
        if(length(v)<eps) return identity.slice()
        const q=swing(f,unit(v))
        return compose(align(rotate(q,u),normal(vec(worldUp)),unit(v)),q)
    }
    function lockedTrack(at,target,{forward='Z',lock='Y',base=identity}={}) {
        const q=normal(vec(base,4)),f=axis(forward),n=axis(lock)
        if(dot(f,n)) throw Error('Track and lock axes must differ')
        return compose(align(rotate(q,f),sub(vec(target),vec(at)),rotate(q,n)),q)
    }
    function stretchTo(start,end,{rest=1,volume=false}={}) {
        const d=length(sub(vec(end),vec(start)))
        if(!Number.isFinite(rest)||rest<=0) throw Error('Invalid rest length')
        const scale=[1,Math.max(.0001,d)/rest,1]
        return {at:mix(start,end,.5),q:dampedTrack(start,end,'Y'),scale:volume?maintainVolume(scale):scale}
    }
    function pivot(value,center,rotation) {
        const p=pose(value), q=rotation.length===4?normal(vec(rotation,4)):quaternion(vec(rotation))
        return {at:add(center,rotate(q,sub(p.at,vec(center)))),q:compose(q,p.q),scale:p.scale}
    }
    function childOf(local,parent) {
        const a=pose(local), b=pose(parent)
        return {at:add(b.at,rotate(b.q,product(b.scale,a.at))),q:compose(b.q,a.q),scale:product(b.scale,a.scale)}
    }
    function relative(world,parent) {
        const b=pose(parent), inv=conjugate(b.q), divide=v=>v.map((x,i)=>x/b.scale[i])
        return {at:divide(rotate(inv,sub(world.at,b.at))),q:compose(inv,world.q),scale:divide(world.scale)}
    }
    function snapshot({at,q,scale}) {
        return {at:at.slice(),q:q.slice(),scale:scale.slice()}
    }
    // Track a fixed GLB node across handoffs. Evaluate the old parent at
    // the switch frame before storing the inverse offset to the new parent.
    const bindings=new Map()
    function attach(frame,id,initial,events) {
        if(typeof id!=='string'||!id||!Array.isArray(events)) throw Error('Expected attachment key and events')
        let state=bindings.get(id)
        if(!state) {
            if(frame!==0) throw Error('Call attach from frame 0')
            state={frame:-1,index:-1,times:[]}
            bindings.set(id,state)
        }
        if(state.frame!==frame-1) throw Error('Call attach once per frame for '+id)
        if(frame && events.length!==state.times.length) throw Error('Keep the attachment schedule fixed')
        for(const [i,event] of events.entries()) {
            if(!Array.isArray(event)||event.length!==2||!Number.isInteger(event[0])||event[0]<=(state.times[i-1]??-1))
                throw Error('Use increasing attachment frames')
            if(!frame) state.times.push(event[0])
            else if(state.times[i]!==event[0]) throw Error('Keep the attachment schedule fixed')
        }
        const old=state.index<0?null:events[state.index][1]
        const result=state.index<0?pose(initial):old===null?state.offset:childOf(state.offset,old)
        if(state.times[state.index+1]===frame) {
            const parent=events[++state.index][1]
            state.offset=parent===null?snapshot(result):relative(result,parent)
        }
        state.frame=frame
        return snapshot(result)
    }
    // Analytical two-link solve. The pole is a world point. Unreachable
    // endpoints clamp to the arm's inner or outer radius.
    function ik(start,target,{lengths=[.5,.5],pole=add(start,[0,0,1])}={}) {
        const [a,b]=vec(lengths,2)
        if(a<=0||b<=0) throw Error('Expected positive IK lengths')
        const delta=sub(vec(target),vec(start)),dist=length(delta),guide=sub(vec(pole),start)
        // Without a target direction, fold towards the pole. For a longer
        // second link the closest reachable end is on the opposite side.
        if(dist<eps) {
            const bend=length(guide)<eps?[0,0,1]:unit(guide)
            const end=add(start,mul(bend,a-b))
            return {joint:add(start,mul(bend,a)),end,gap:length(sub(target,end))}
        }
        const n=unit(delta), d=Math.max(Math.abs(a-b),Math.min(a+b,dist))
        const v=project(guide,n), bend=length(v)<eps?perpendicular(n):unit(v)
        const x=(d*d+(a-b)*(a+b))/(2*d)
        const joint=add(start,add(mul(n,x),mul(bend,Math.sqrt(Math.max(0,a*a-x*x)))))
        return {joint,end:add(start,mul(n,d)),gap:Math.abs(dist-d)}
    }
    // Arc length table for a polyline or interpolating Catmull-Rom curve.
    function rail(points,samples) {
        if(!Array.isArray(points)||points.length<2||!Number.isInteger(samples)||samples<1||
           (points.length-1)*samples>65535) throw Error('Invalid curve size or samples')
        for(const p of points) vec(p)
        const table=[{p:points[0],s:0}]
        let total=0
        for(let i=1;i<points.length;i++) {
            const a=points[i-2]||points[0], b=points[i-1], c=points[i], d=points[i+1]||c
            for(let j=1;j<=samples;j++) {
                const u=j/samples
                const p=j===samples?c:b.map((x,k)=>x+.5*u*((c[k]-a[k])+u*((2*a[k]-5*x+4*c[k]-d[k])+
                    u*(3*(x-c[k])+d[k]-a[k]))))
                const step=length(sub(p,table[table.length-1].p))
                if(step>eps) table.push({p,s:total+=step})
            }
        }
        if(!total) throw Error('Zero length path')
        return u=>{
            if(!Number.isFinite(u)) throw Error('Invalid path progress')
            const s=clamp(u)*total
            let l=0,r=table.length-1
            while(l+1<r) {
                const mid=(l+r)>>1
                if(table[mid].s<s) l=mid
                else r=mid
            }
            const a=table[l],b=table[r]
            return mix(a.p,b.p,(s-a.s)/(b.s-a.s))
        }
    }
    function followPath(points,t,{samples=1}={}) {
        return rail(points,samples)(t)
    }
    function clampTo(point,points,{axis:name='X',cyclic=false,samples=1}={}) {
        const at=rail(points,samples), n=axis(name)
        let min=Infinity,max=-Infinity
        for(const p of points) {
            const s=dot(p,n)
            min=Math.min(s,min)
            max=Math.max(s,max)
        }
        if(max===min) throw Error('No span on clamp axis')
        const u=(dot(vec(point),n)-min)/(max-min)
        return at(cyclic&&(u<0||u>1)?u-Math.floor(u):u)
    }
    function splineIK(points,segments,{samples=8}={}) {
        const at=rail(points,samples)
        const count=Array.isArray(segments)?segments.length:segments
        if(!Number.isInteger(count)||count<1||count>4095) throw Error('Invalid spline segment count')
        const sizes=Array.isArray(segments)?segments:Array(count).fill(1)
        if(sizes.some(x=>!(x>0)||!Number.isFinite(x))) throw Error('Invalid spline lengths')
        const total=sizes.reduce((a,b)=>a+b)
        let s=0
        return [at(0),...sizes.map(v=>at((s+=v)/total))]
    }

    // Closest point on a triangle, with segment fallback for collapsed faces.
    function nearest(p,a,b,c) {
        const ab=sub(b,a),ac=sub(c,a),n=cross(ab,ac)
        const nn=dot(n,n), ap=sub(p,a)
        if(nn>0) {
            const u=dot(cross(ap,ac),n)/nn, v=dot(cross(ab,ap),n)/nn
            if(u>=0&&v>=0&&u+v<=1) return sub(p,mul(n,dot(n,ap)/nn))
        }
        let best,score=Infinity
        for(const [x,y] of [[a,b],[b,c],[c,a]]) {
            const step=sub(y,x), t=clamp(dot(sub(p,x),step)/(dot(step,step)||1))
            const q=mix(x,y,t), delta=sub(p,q), d=dot(delta,delta)
            if(d<score) {best=q; score=d}
        }
        return best
    }
    // Build once for each immutable mesh. Store only triangle offsets in
    // leaves. Traverse nearer boxes first to prune entire subtrees.
    const surfaces=new WeakMap()
    function tree(mesh) {
        const {vertices:v,indices:f}=mesh
        if(!Array.isArray(v)||!Array.isArray(f)||!f.length||f.length%3||v.length>65535||
           f.length>3*131072) throw Error('Expected triangle mesh')
        for(const p of v) vec(p)
        if(f.some(i=>!Number.isInteger(i)||i<0||i>=v.length)) throw Error('Invalid triangle index')
        // Sort once in Morton order instead of re-sorting every subtree.
        // A 30-bit spatial code plus a 17-bit triangle id fits in a JS number.
        const min=[Infinity,Infinity,Infinity], max=[-Infinity,-Infinity,-Infinity]
        for(const p of v) for(let k=0;k<3;k++) {
            min[k]=Math.min(min[k],p[k])
            max[k]=Math.max(max[k],p[k])
        }
        const scale=1023/(Math.max(...sub(max,min))||1)
        function spread(x) {
            x=(x|(x<<16))&0x030000ff
            x=(x|(x<<8))&0x0300f00f
            x=(x|(x<<4))&0x030c30c3
            return (x|(x<<2))&0x09249249
        }
        const count=f.length/3, order=new Float64Array(count)
        for(let i=0;i<count;i++) {
            const a=v[f[3*i]],b=v[f[3*i+1]],c=v[f[3*i+2]]
            let code=0
            for(let k=0;k<3;k++) {
                const center=(a[k]+b[k]+c[k])/3
                code|=spread(Math.round((center-min[k])*scale))<<k
            }
            order[i]=code*131072+i
        }
        order.sort()
        function split(start,end) {
            if(end-start>12) {
                const mid=(start+end)>>1,left=split(start,mid),right=split(mid,end)
                return {left,right,lo:left.lo.map((x,i)=>Math.min(x,right.lo[i])),
                        hi:left.hi.map((x,i)=>Math.max(x,right.hi[i]))}
            }
            const lo=[Infinity,Infinity,Infinity], hi=[-Infinity,-Infinity,-Infinity], offsets=[]
            for(let i=start;i<end;i++) {
                const base=3*(order[i]%131072)
                offsets.push(base)
                for(let j=base;j<base+3;j++) {
                    const p=v[f[j]]
                    for(let k=0;k<3;k++) {
                        lo[k]=Math.min(lo[k],p[k])
                        hi[k]=Math.max(hi[k],p[k])
                    }
                }
            }
            return {lo,hi,offsets}
        }
        return split(0,count)
    }
    function shrinkwrap(point,mesh,{offset=0}={}) {
        vec(point)
        if(!Number.isFinite(offset)) throw Error('Invalid surface offset')
        if(!surfaces.has(mesh)) surfaces.set(mesh,tree(mesh))
        const {vertices:v,indices:f}=mesh
        let best,score=Infinity,index=Infinity
        function distance(node) {
            let d=0
            for(let i=0;i<3;i++) d+=Math.max(0,node.lo[i]-point[i],point[i]-node.hi[i])**2
            return d
        }
        function visit(node,d) {
            if(d>score) return
            if(!node.offsets) {
                const a=distance(node.left),b=distance(node.right)
                if(a<=b) {visit(node.left,a); visit(node.right,b)}
                else {visit(node.right,b); visit(node.left,a)}
                return
            }
            for(const i of node.offsets) {
                const p=nearest(point,v[f[i]],v[f[i+1]],v[f[i+2]])
                const delta=sub(p,point), s=dot(delta,delta)
                if(s<score || (s===score && i<index)) {score=s; best=p; index=i}
            }
        }
        visit(surfaces.get(mesh),0)
        if(!offset) return best
        const a=v[f[index]],b=v[f[index+1]],c=v[f[index+2]]
        return add(best,mul(normal(cross(sub(b,a),sub(c,a))),offset))
    }

    const api={copyLocation:copy,copyRotation:copy,copyScale:copy,copyTransforms,
        limitLocation:limit,limitRotation:limit,limitScale:limit,limitDistance,maintainVolume,transform,
        clampTo,dampedTrack,lockedTrack,trackTo,stretchTo,childOf,floor,followPath,pivot,ik,splineIK,shrinkwrap}
    return frame=>({...api,attach:(id,initial,events)=>attach(frame,id,initial,events)})
})()
