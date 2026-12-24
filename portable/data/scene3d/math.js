// SPDX-License-Identifier: GPL-3.0-only
// Math and Vector Math use Blender 5.3 operation IDs and socket order.
// Keep them separate from the scene's global JS Math and vector helpers.
const stageMath=(()=>{
    const f=Math.fround
    const clip=x=>Math.max(-1,Math.min(1,x))
    const soft=(x,y,k)=>k>0 ? k*Math.max(1-Math.abs(x-y)/k,0)**3/6 : 0
    const mod=(x,y)=>y===0?0:x-y*Math.floor(f(x/y))
    const scalar={
        ADD:(x,y)=>x+y, SUBTRACT:(x,y)=>x-y, MULTIPLY:(x,y)=>x*y,
        DIVIDE:(x,y)=>y===0?0:x/y, MULTIPLY_ADD:(x,y,z)=>x*y+z,
        POWER:(x,y)=>x<0&&!Number.isInteger(y)||x===0&&y<0?0:x**y,
        LOGARITHM:(x,y)=>x>0&&y>0&&y!==1?Math.log(x)/Math.log(y):0,
        SQRT:x=>x>0?Math.sqrt(x):0, INVERSE_SQRT:x=>x>0?1/Math.sqrt(x):0,
        ABSOLUTE:Math.abs, EXPONENT:Math.exp,
        MINIMUM:(x,y)=>Math.min(x,y), MAXIMUM:(x,y)=>Math.max(x,y),
        LESS_THAN:(x,y)=>Number(x<y), GREATER_THAN:(x,y)=>Number(x>y),
        SIGN:Math.sign, COMPARE:(x,y,z)=>Number(Math.abs(x-y)<=Math.max(z,1.1920929e-7)),
        SMOOTH_MIN:(x,y,z)=>Math.min(x,y)-soft(x,y,z),
        SMOOTH_MAX:(x,y,z)=>Math.max(x,y)+soft(x,y,z),
        ROUND:Math.round, FLOOR:Math.floor, CEIL:Math.ceil, TRUNC:Math.trunc,
        FRACT:x=>x-Math.floor(x), MODULO:(x,y)=>y===0?0:x%y, FLOORED_MODULO:mod,
        WRAP:(x,hi,lo)=>hi===lo?lo:x-f(f(hi-lo)*Math.floor(f(f(x-lo)/f(hi-lo)))),
        SNAP:(x,y)=>y===0?0:y*Math.floor(f(x/y)),
        PINGPONG:(x,y)=>y===0?0:Math.abs(mod(x+y,2*y)-y),
        SINE:Math.sin, COSINE:Math.cos, TANGENT:Math.tan,
        ARCSINE:x=>Math.asin(clip(x)), ARCCOSINE:x=>Math.acos(clip(x)),
        ARCTANGENT:Math.atan, ARCTAN2:Math.atan2,
        SINH:Math.sinh, COSH:Math.cosh, TANH:Math.tanh,
        RADIANS:x=>x*rad, DEGREES:x=>x/rad
    }
    function math(op,x,y=0,z=0) {
        const fn=scalar[op.toUpperCase()]
        if(typeof fn!=='function') throw Error('Unknown math operation: '+op)
        if(!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(z)) throw Error('Expected numeric math operands')
        return fn(f(x),f(y),f(z))
    }

    const unary=['ABSOLUTE','SIGN','ROUND','FLOOR','CEIL','FRACTION','SINE','COSINE','TANGENT']
    const binary=['ADD','SUBTRACT','MULTIPLY','DIVIDE','POWER','MINIMUM','MAXIMUM','MODULO','SNAP']
    function xyz(p) {
        if(!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite)) throw Error('Expected an XYZ vector')
        return p
    }
    function vector(op,a,b,c) {
        op=op.toUpperCase()
        xyz(a)
        if(op==='LENGTH') return Math.hypot(...a)
        if(op==='NORMALIZE') return unit(a)
        if(op==='SCALE') {
            if(!Number.isFinite(b)) throw Error('Expected a scale factor')
            return mul(a,b)
        }
        if(unary.includes(op)) return a.map(x=>math(op==='FRACTION'?'FRACT':op,x))
        xyz(b)
        if(binary.includes(op)) return a.map((x,i)=>math(op,x,b[i]))
        switch(op) {
        case 'MULTIPLY_ADD': case 'WRAP':
            xyz(c)
            return a.map((x,i)=>math(op,x,b[i],c[i]))
        case 'CROSS_PRODUCT': return cross(a,b)
        case 'DOT_PRODUCT': return dot(a,b)
        case 'DISTANCE': return Math.hypot(...sub(a,b))
        case 'PROJECT': return mul(b,math('DIVIDE',dot(a,b),dot(b,b)))
        case 'REFLECT': {
            const n=unit(b)
            return sub(a,mul(n,2*dot(a,n)))
        }
        case 'REFRACT': {
            if(!Number.isFinite(c)) throw Error('Expected a refractive index')
            const n=unit(b), cos=dot(n,a), k=1-c*c*(1-cos*cos)
            return k<0?[0,0,0]:sub(mul(a,c),mul(n,c*cos+Math.sqrt(k)))
        }
        case 'FACEFORWARD': return mul(a,dot(b,xyz(c))<0?1:-1)
        default: throw Error('Unknown vector operation: '+op)
        }
    }
    return {math,vector}
})()
