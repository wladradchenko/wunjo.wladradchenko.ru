// SPDX-License-Identifier: GPL-3.0-only
// Solve the active view during the ordered bake. Playback only needs the
// resulting camera transform and lens samples, even when seeking backwards.
const stageCamera=(()=>{
    let previous
    const xyz=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)
    function rotate(q,p) {
        const axis=q.slice(0,3),v=cross(axis,p)
        return add(p,mul(add(mul(v,q[3]),cross(axis,v)),2))
    }

    // Resolve tracked keys in the same scale -> rotation -> translation order
    // as the GLB hierarchy. Explicit radii are always in world metres.
    function subjects(nodes) {
        let index
        return (item,i)=>{
            const spec=typeof item==='string'||Array.isArray(item)?{at:item}:item
            let at=spec?.at, radius=0, name=spec?.name
            if(typeof at==='string') {
                index??=new Map(nodes.map(n=>[n.id,n]))
                let n=index.get(at)
                if(!n) throw Error('Draw tracked object before shot(): '+at)
                name??=at
                if(n.kind==='sphere') radius=Math.max(...n.size)/2
                if(n.kind==='box'||n.kind==='cylinder') radius=Math.hypot(...n.size)/2
                at=n.at
                let depth=0
                while(n.parent) {
                    n=index.get(n.parent)
                    if(!n||++depth>nodes.length) throw Error('Invalid tracked parent hierarchy')
                    at=add(n.at,rotate(n.q,at.map((v,j)=>v*n.size[j])))
                    radius*=Math.max(...n.size.map(Math.abs))
                }
            }
            radius=spec?.radius??radius
            if(!xyz(at)||!Number.isFinite(radius)||radius<0) throw Error('Expected a camera target XYZ or {at,radius}')
            return {at,radius,name:String(name??i).slice(0,120)}
        }
    }

    function orbit([yaw,pitch,distance]) {
        if(!(distance>0)||Math.abs(pitch)>90) throw Error('Invalid orbit pitch or distance')
        const r=distance*Math.cos(pitch*rad)
        return [r*Math.sin(yaw*rad),distance*Math.sin(pitch*rad),r*Math.cos(yaw*rad)]
    }

    function obscures(eye,subject,blocker) {
        const ray=sub(subject.at,eye), v=sub(blocker.at,eye)
        const k=dot(v,ray)/dot(ray,ray)
        return k>0&&k<1&&Math.hypot(...sub(v,mul(ray,k)))<blocker.radius
    }

    function shoot(api,nodes,targets,o={},start=0) {
        const {frame,fps,aspect,time}=api
        const resolve=subjects(nodes)
        const points=(Array.isArray(targets)&&!xyz(targets)?targets:[targets]).map(resolve)
        if(!points.length) throw Error('A shot needs a subject')
        const {fov=45,roll=0,margin=.06,lag=0,handheld=0,screen=[.5,.5],fit=true}=o
        if(![fov,roll,margin,lag,handheld].every(Number.isFinite)||fov<1||fov>175||
           margin<0||margin>=.5||lag<0||handheld<0||!Array.isArray(screen)||screen.length!==2||
           !screen.every(v=>Number.isFinite(v)&&v>margin&&v<1-margin))
            throw Error('Invalid camera settings. Keep screen inside the safe margins.')
        if([o.orbit,o.offset,o.eye].filter(v=>v!==undefined).length>1)
            throw Error('Choose one of orbit, offset or eye')
        const center=o.target!==undefined?resolve(o.target,0).at:
            mul(points.reduce((sum,p)=>add(sum,p.at),[0,0,0]),1/points.length)
        if(o.orbit!==undefined&&!xyz(o.orbit)||o.offset!==undefined&&!xyz(o.offset))
            throw Error('Use orbit [yaw,pitch,distance] or offset [x,y,z]')
        let focus=center
        let eye=o.eye??add(center,o.orbit?orbit(o.orbit):o.offset??[0,0,4])
        if(!xyz(eye)) throw Error('Invalid camera position')
        const cut=frame>0&&frame===start
        const blend=lag>0&&!cut&&previous?.frame===frame-1?2**(-1/(fps*lag)):0
        if(blend) {
            focus=mix(focus,previous.focus,blend)
            eye=mix(eye,previous.eye,blend)
        }
        const delta=sub(eye,focus)
        const wanted=Math.hypot(...delta)
        if(wanted<1e-6) throw Error('Camera eye and target coincide')
        const back=unit(delta)
        // Small continuous, deterministic handheld drift. Do not feed this
        // back into the follow filter or it will accumulate over the shot.
        const drift=k=>handheld*(.65*Math.sin(time*(7+k)+k)+.35*Math.sin(time*(17+2*k)+k))
        const bank=roll+drift(3)*25
        const q=aim(mul(back,-1),bank)
        const right=rotate(q,[1,0,0]),up=rotate(q,[0,1,0])
        const h=Math.tan(fov*rad/2),w=h*aspect
        const safe=1-2*margin, sx=w*safe, sy=h*safe
        const shift=(v,k)=>handheld?Math.max(-.99*safe,Math.min(.99*safe,v+drift(k))):v
        const dx=w*shift(2*screen[0]-1,1),dy=h*shift(1-2*screen[1],2)

        // For each side plane solve the minimum dolly distance that keeps
        // the entire sphere inside. Off-centre framing moves the eye along
        // the image plane as the distance changes.
        function required(p) {
            const v=sub(p.at,focus),z=dot(v,back),x=dot(v,right),y=dot(v,up)
            const ax=z*sx+p.radius*Math.hypot(1,sx),ay=z*sy+p.radius*Math.hypot(1,sy)
            return Math.max(z+p.radius+.011,(ax+x)/(sx-dx),(ax-x)/(sx+dx),
                            (ay+y)/(sy-dy),(ay-y)/(sy+dy))
        }
        const needed=points.map(required)
        let distance=wanted
        if(fit) {
            for(const d of needed) distance=Math.max(distance,d)
            // Pull back immediately to protect the frame. Ease back in.
            if(blend) distance=Math.max(distance,mix(wanted,previous.distance,blend))
        }
        previous={frame,focus,eye,distance}
        const offset=sub(sub(back,mul(right,dx)),mul(up,dy))
        const position=add(focus,mul(offset,distance))
        const aimAt=sub(position,mul(back,distance))
        api.camera(position,aimAt,fov,bank)
        const camera=nodes[nodes.length-1]
        if(cut) camera.cut=true
        const blockers=(o.blockers??[]).map(resolve)
        const warnings=[]
        for(let i=0;i<points.length;i++) {
            const p=points[i]
            if(needed[i]>distance+1e-6) warnings.push({subject:p.name,reason:'outside_margin'})
            const blocker=blockers.find(b=>obscures(position,p,b))
            if(blocker) warnings.push({subject:p.name,reason:'blocked',by:blocker.name})
            if(warnings.length>=12) break
        }
        if(warnings.length) camera.warnings=warnings
        return {eye:position,target:aimAt,fov,roll:bank,distance,warnings}
    }

    return function attach(api,nodes) {
        api.shot=(targets,options)=>shoot(api,nodes,targets,options)
        api.cuts=markers=>{
            if(!Array.isArray(markers)||markers[0]?.[0]!==0) throw Error('Start cuts at frame 0')
            let active=markers[0],last=-1
            for(const row of markers) {
                if(!Number.isInteger(row[0])||row[0]<=last) throw Error('Cut frames must increase')
                if(row[0]<=api.frame) active=row
                last=row[0]
            }
            return shoot(api,nodes,active[1],active[2],active[0])
        }
    }
})()
