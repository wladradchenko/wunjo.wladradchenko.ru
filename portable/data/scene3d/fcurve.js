// SPDX-License-Identifier: GPL-3.0-only
// Scalar curve sampling for Scene.js. Parameter names and ordering follow
// Blender 5.3 F-Curve modifiers (blenkernel/intern/fmodifier.cc).
const stageFCurve=(()=>{
    function sample(keys,t) {
        if(t<=keys[0][0]) return keys[0][1]
        let lo=0,hi=keys.length-1
        if(t>=keys[hi][0]) return keys[hi][1]
        while(hi-lo>1) {
            const mid=(lo+hi)>>1
            if(t<keys[mid][0]) hi=mid
            else lo=mid
        }
        const [start,a,kind='linear',direction,shape]=keys[lo]
        const [end,b]=keys[hi]
        const u=(t-start)/(end-start)
        return mix(a,b,stageMotion.ease(u,kind,direction,shape))
    }

    function weight(m,t) {
        if(m.mute) return 0
        const w=clamp(m.influence??1)
        if(!m.range) return w
        const [a,b]=m.range
        if(t<a||t>b) return 0
        if(m.blend_in>0&&t<a+m.blend_in) return w*(t-a)/m.blend_in
        if(m.blend_out>0&&t>b-m.blend_out) return w*(b-t)/m.blend_out
        return w
    }

    function cycle(keys,t,m) {
        const [a,x]=keys[0],[b,y]=keys[keys.length-1]
        if(a===b||t>=a&&t<=b) return [t,0]
        const before=t<a, span=b-a
        const mode=(before?m.mode_before:m.mode_after)??'REPEAT'
        const limit=before?m.cycles_before:m.cycles_after
        const n=Math.ceil((before?a-t:t-b)/span)
        if(mode==='NONE'||limit>0&&n>limit) return [t,0]
        const k=before?-n:n, frame=t-k*span
        switch(mode) {
        case 'REPEAT': return [frame,0]
        case 'REPEAT_OFFSET': return [frame,k*(y-x)]
        case 'MIRROR': return [n%2?a+b-frame:frame,0]
        default: throw Error('Unknown cycle mode: '+mode)
        }
    }

    function generate(m,t) {
        const c=m.coefficients??[0,1]
        if(!Array.isArray(c)||!c.length||!c.every(Number.isFinite)) throw Error('Expected polynomial coefficients')
        if(m.mode==='POLYNOMIAL_FACTORISED') {
            if(c.length%2) throw Error('Expected pairs of polynomial coefficients')
            let value=1
            for(let i=0;i<c.length;i+=2) value*=c[i]*t+c[i+1]
            return value
        }
        return c.reduceRight((v,k)=>v*t+k,0)
    }

    function wave(m,t) {
        const x=t*(m.phase_multiplier??1)+(m.phase_offset??0)
        let y
        switch(m.function_type??'SIN') {
        case 'SIN': y=Math.sin(x); break
        case 'COS': y=Math.cos(x); break
        case 'TAN': if(Math.abs(Math.cos(x))<1e-7) return 0; y=Math.tan(x); break
        case 'LN': if(x<=1) return 0; y=Math.log(x); break
        case 'SQRT': if(x<=0) return 0; y=Math.sqrt(x); break
        case 'SINC': y=Math.abs(x)<.0001?1:Math.sin(Math.PI*x)/(Math.PI*x); break
        default: throw Error('Unknown function generator: '+m.function_type)
        }
        return y*(m.amplitude??1)+(m.value_offset??0)
    }

    function envelope(m,t,value) {
        if(!m.points?.length) return value
        const min=m.default_min??-1,max=m.default_max??1
        if(max<=min) throw Error('Invalid envelope bounds')
        const [a,b]=path(m.points.map(([x,l,h])=>[x,[l,h]]),t)
        return mix(a,b,(value-(m.reference_value??0)-min)/(max-min))
    }

    // Perlin lattice gradients. Jenkins lookup3 finalizer, using the same
    // coordinate seed and gradient convention as Blender's 2D noise.
    const rotations=[14,11,25,16,4,14,24]
    function gradient(ix,iy,x,y) {
        const seed=0xdeadbeef+21
        let a=seed+ix,b=seed+iy,c=seed
        for(const shift of rotations) {
            const v=((c^b)-((b<<shift)|(b>>>(32-shift))))|0
            c=a; a=b; b=v
        }
        const u=(b&4)?y:x,v=(b&4)?x:y
        return (b&1?-u:u)+(b&2?-2:2)*v
    }
    const fade=u=>u*u*u*(u*(u*6-15)+10)
    const repeat=x=>x%100000+(Math.abs(x)>=1e6 ? .5 : 0)
    function perlin(x,y) {
        x=repeat(x); y=repeat(y)
        const i=Math.floor(x),j=Math.floor(y),u=x-i,v=y-j
        const row=k=>mix(gradient(i,j+k,u,v-k),gradient(i+1,j+k,u-1,v-k),fade(u))
        return .6616*mix(row(0),row(1),fade(v))
    }
    function noise(m,t,value) {
        const {scale=1,offset=0,phase=1,depth=0,roughness=.5,lacunarity=2,strength=1}=m
        if(!Number.isInteger(depth)||depth<0||depth>32767) throw Error('Invalid noise depth')
        const f=Math.fround
        const frequencyScale=scale===0?0:f(1/f(scale))
        const x=f(f(f(f(t)-f(offset))*frequencyScale)+f(.61803398874))
        let sum=0,total=0,amplitude=1,frequency=1
        for(let i=0;i<=depth;i++) {
            sum+=amplitude*perlin(f(x*frequency),f(f(phase)*frequency))
            total+=amplitude
            amplitude*=roughness
            frequency=f(frequency*lacunarity)
        }
        const n=.5+.5*sum/total
        switch(m.blend_type??'REPLACE') {
        case 'ADD': return value+n*strength
        case 'SUBTRACT': return value-n*strength
        case 'MULTIPLY': return value*n*strength
        case 'REPLACE': return value+(n-.5)*strength
        default: throw Error('Unknown noise blend: '+m.blend_type)
        }
    }

    function gaussian(keys,t,{filter_width=6,sigma=.33}) {
        if(!Number.isInteger(filter_width)||filter_width<1||filter_width>32||!(sigma>0)) throw Error('Use filter_width 1..32 and positive sigma')
        const radius=filter_width*sigma
        function at(frame) {
            let sum=sample(keys,frame),weight=1
            for(let i=1;i<=filter_width;i++) {
                const w=Math.exp(-.5*(i/radius)**2)
                sum+=w*(sample(keys,frame-i)+sample(keys,frame+i))
                weight+=2*w
            }
            return sum/weight
        }
        const start=Math.floor(t)
        return start===t?at(t):mix(at(start),at(start+1),t-start)
    }

    const limit=(x,min=-Infinity,max=Infinity)=>Math.max(min,Math.min(max,x))
    return function fcurve(keys,t,mods=[]) {
        if(!Number.isFinite(t)||!Array.isArray(keys)||!keys.length||!Array.isArray(mods))
            throw Error('Expected fcurve(keys,frame,modifiers)')
        for(let i=0;i<keys.length;i++) {
            const [x,y]=keys[i]
            if(!Number.isFinite(x)||!Number.isFinite(y)||i&&x<=keys[i-1][0])
                throw Error('Expected scalar keys in increasing frame order')
        }
        // Time transforms operate from last to first. Value transforms
        // then use the remapped frame in the original stack order.
        let offset=0
        for(let i=mods.length-1;i>=0;i--) {
            const m=mods[i],w=weight(m,t)
            if(!w) continue
            if(i&&(m.type==='CYCLES'||m.type==='SMOOTH')) throw Error('CYCLES or SMOOTH must be first')
            if(m.type==='CYCLES') {
                const [frame,delta]=cycle(keys,t,m)
                t=mix(t,frame,w)
                offset=delta
            } else if(m.type==='LIMITS') {
                t=mix(t,limit(t,m.min_x,m.max_x),w)
            } else if(m.type==='STEPPED') {
                const {frame_step=2,frame_offset=0}=m
                if(!(frame_step>0)) throw Error('Expected positive frame_step')
                t=mix(t,frame_offset+frame_step*Math.trunc((t-frame_offset)/frame_step),w)
            }
        }
        let y=sample(keys,t)
        for(const m of mods) {
            const w=weight(m,t)
            if(!w) continue
            let v
            switch(m.type) {
            case 'GENERATOR': v=generate(m,t)+(m.use_additive?y:0); break
            case 'FNGENERATOR': v=wave(m,t)+(m.use_additive?y:0); break
            case 'ENVELOPE': v=envelope(m,t,y); break
            case 'CYCLES': v=y+offset; break
            case 'NOISE': v=noise(m,t,y); break
            case 'LIMITS': v=limit(y,m.min_y,m.max_y); break
            case 'STEPPED': continue
            case 'SMOOTH': v=gaussian(keys,t,m); break
            default: throw Error('Unknown curve modifier: '+m.type)
            }
            y=mix(y,v,w)
        }
        if(!Number.isFinite(y)) throw Error('Invalid F-Curve result')
        return y
    }
})()
