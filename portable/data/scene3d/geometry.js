// SPDX-License-Identifier: GPL-3.0-only
// Geometry is immutable for a shot. Only transforms cross the JS boundary per frame.
const stageGeometry=Object.create(null)
function stageShapes(put,frame) {
    const one=[1,1,1]
    function emit(kind,id,at,size,color,o,generate) {
        if(!frame && !stageGeometry[kind]) stageGeometry[kind]=generate()
        put(kind,id,at,size,color,o)
    }
    function mesh(id,at,vertices,indices,color,o={}) {
        emit('mesh:'+id,id,at,o.scale||one,color,o,()=>({vertices,indices}))
    }
    // Join rings without a UV seam so normals wrap smoothly.
    function surface(rows,n,point,closed=false) {
        if(rows<2 || n<3 || rows*n>65535) throw Error('Invalid surface size')
        const vertices=[],indices=[]
        for(let j=0;j<rows;j++) for(let i=0;i<n;i++) {
            vertices.push(point(j,2*Math.PI*i/n))
            if(!closed && j+1===rows) continue
            const a=j*n+i,b=j*n+(i+1)%n,step=j+1===rows?-j*n:n
            indices.push(a,a+step,b,b,a+step,b+step)
        }
        return {vertices,indices}
    }
    function lathe(id,at,profile,color,o={}) {
        const n=o.segments||28
        emit('profile:'+JSON.stringify([n,profile]),id,at,o.scale||one,color,o,()=>{
            // Each row describes height, X radius, optional Z radius and Z offset.
            return surface(profile.length,n,(j,u)=>{
                const [y,x,z=x,dz=0]=profile[j]
                return [Math.max(.00001,x)*Math.cos(u),y,dz+Math.max(.00001,z)*Math.sin(u)]
            })
        })
    }
    function torus(id,at,radius,tube,color,o={}) {
        const n=o.segments||48
        emit('torus:'+JSON.stringify([radius,tube,n]),id,at,o.scale||one,color,o,()=>{
            return surface(10,n,(j,u)=>{
                const a=j*Math.PI/5,r=radius+tube*Math.cos(a)
                return [r*Math.cos(u),tube*Math.sin(a),r*Math.sin(u)]
            },true)
        })
    }
    function tube(id,points,radius,color,o={}) {
        emit('tube:'+id,id,o.at||[0,0,0],o.scale||one,color,o,()=>{
            let x
            const axes=points.map((p,j)=>{
                const y=unit(sub(points[j+1]||p,points[j-1]||p))
                if(!x || Math.abs(dot(x,y))>.999) x=Math.abs(y[0])<.95?[1,0,0]:[0,1,0]
                x=unit(sub(x,mul(y,dot(x,y))))
                return [x,cross(x,y)]
            })
            return surface(points.length,o.segments||12,(j,u)=>{
                const [x,z]=axes[j]
                const r=Array.isArray(radius)?radius[j]:radius
                return add(points[j],mul(add(mul(x,Math.cos(u)),mul(z,Math.sin(u))),r))
            })
        })
    }
    function roundedBox(id,at,size,radius,color,o={}) {
        emit('bevel:'+JSON.stringify([size,radius]),id,at,o.scale||one,color,o,()=>{
            const vertices=[],indices=[],r=Math.min(radius,.499*Math.min(...size))
            if(!(r>0)) throw Error('Use positive box dimensions and bevel radius')
            const extent=size.map(v=>v*.5-r)
            const steps=[-1,-.67,-.33,0,0,.33,.67,1],n=steps.length
            for(let axis=0;axis<3;axis++) for(const sign of [-1,1]) {
                for(let i=0;i<n;i++) for(let j=0;j<n;j++) {
                    const v=[sign,steps[i]*sign,steps[j]]
                    const s=[sign,i<n/2?-sign:sign,j<n/2?-1:1]
                    const p=unit(v).map((a,k)=>s[k]*extent[(k+axis)%3]+r*a)
                    const a=vertices.length
                    vertices.push(p.slice(3-axis).concat(p.slice(0,3-axis)))
                    if(i+1<n && j+1<n) indices.push(a,a+n,a+1,a+1,a+n,a+n+1)
                }
            }
            return {vertices,indices}
        })
    }
    function capsule(id,a,b,r,color,o={}) {
        const delta=sub(b,a),d=unit(delta),length=Math.hypot(...delta)
        const q=d[1]<-.999999?[1,0,0,0]:unit([d[2],0,-d[0],1+d[1]])
        const profile=[]
        for(let i=0;i<=10;i++){
            const u=(i-5)*Math.PI/10
            if(i===5) profile.push([-.5,r])
            profile.push([(i<5?-.5:.5)+Math.sin(u)*r/Math.max(length,.0001),r*Math.cos(u)])
        }
        // Bake the cap proportions once. Animated segments stretch along their axis.
        emit('capsule:'+id,id,mix(a,b,.5),[1,Math.max(length,.0001),1],color,{...o,q},()=>
            surface(profile.length,16,(j,u)=>[profile[j][1]*Math.cos(u),profile[j][0],profile[j][1]*Math.sin(u)]))
    }
    return {mesh,lathe,torus,tube,roundedBox,capsule}
}
