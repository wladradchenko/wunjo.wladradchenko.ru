// SPDX-License-Identifier: GPL-3.0-only
// An open camera side, padded corners and a bank of lights behind each fighter.
function stageArena(api,id,o={}) {
    const {box,sphere,link,group,roundedBox,torus,light,mesh,frame}=api
    const {name='Ring',canvas='#203557',red='#e62844',blue='#126be3',radius=2.18}=o
    const k=s=>id+'/'+s
    group(id,o.at||[0,0,0],{name})
    const part={parent:id,owner:id},white='#ede8d9',steel='#28314e',ink='#090e21'
    const floor=2*radius+.44
    box(k('canvas'),[0,-.08,0],[floor,.16,floor],canvas,part)
    for(const r of [1.16,1.21])
        torus(k('mark'+r),[0,.001,0],r,.005,'#446186',{...part,segments:96})
    for(const side of [-1,1]) {
        const color=side===-1?red:blue
        for(const depth of (o.frontPosts?[-1,1]:[-1])) {
            const p=[radius*side,0,radius*depth],a='pad'+side+':'+depth
            link(k(a+'post'),p,add(p,[0,1.54,0]),.075,steel,part)
            roundedBox(k(a),[p[0]*.93,.879,p[2]*.93],[.234,1.29,.23],.068,color,
                       {...part,rotation:[0,side*depth*45,0],roughness:.32})
            for(const h of [.334,1.42])
                roundedBox(k(a+h),[p[0]*.93,h,p[2]*.93],[.238,.042,.234],.018,white,
                           {...part,rotation:[0,side*depth*45,0]})
        }
    }
    ;[blue,white,white,red].forEach((color,i)=>{
        const y=.36+.33*i,r=radius*.94
        for(const side of [-1,1])
            link(k('side'+side+i),[side*r,y,-r],[side*r,y,r],.021,color,part)
        link(k('back'+i),[-r,y,-r],[r,y,-r],.021,color,part)
        for(const x of [-1.05,1.05])
            link(k('tape'+x+i),[x-.044,y,-r],[x+.044,y,-r],.023,ink,part)
    })
    for(const x of [-1.05,1.05]) box(k('strap'+x),[x,.857,-radius*.94],[.041,1.04,.017],steel,part)
    if(o.stadium===false) return
    const stage=k('stands'),set={owner:stage,parent:stage}
    group(stage,[0,0,0],{parent:id,name:o.standsName||'Stadium'})
    box(k('wall'),[0,2,-10],[36,18,.5],ink,set)
    for(const side of [-1,1]) {
        box(k('wing'+side),[side*10,2,0],[.4,18,22],ink,set)
        const led=side<0?'#fc364c':'#337bff'
        for(const y of [1.36,1.44])
            link(k('led'+side+y),[0,y,-6],[side*8,y,-6],.011,led,{...set,glow:.85})
    }
    // Thousands of little faces and phone lights, batched into one mesh per colour.
    let seed=417
    function random() {
        seed=(Math.imul(seed,1664525)+1013904223)>>>0
        return seed/4294967296
    }
    const palette=['#0a0e22','#0f1530','#141d37','#192643','#59ccff','#f25948','#fff8de']
    palette.forEach((color,i)=>{
        const v=[],tri=[]
        if(!frame) for(let n=0;n<(i<4?285:47);n++) {
            const x=random()*18-9,y=random()*(i<4?2.45:1.55)+(i<4?-.69:1.48)
            const z=-5-random()*2,d=i<4?.04+.055*random():.008+.018*random()
            const oval=(w,h,dy)=>{
                const j=v.length
                for(let a=0;a<10;a++) v.push([x+w*Math.cos(a*Math.PI/5),y+dy+h*Math.sin(a*Math.PI/5),z])
                for(let a=1;a<9;a++) tri.push(j,j+a,j+a+1)
            }
            oval(d,d*1.05,0)
            if(i<4) oval(d*1.97,d*1.63,-2.26*d)
        }
        mesh(k('tier'+i),[0,0,0],v,tri,color,{...set,glow:i<4?0:1})
    })
    for(let i=-2;i<=2;i++) {
        const panel=k('lights'+i)
        group(panel,[i*2.86,2.77,-3.72],{...set,rotation:[16,-i*9,-i*3]})
        const local={...set,parent:panel}
        roundedBox(panel+'frame',[0,0,0],[1.41,.588,.188],.085,'#1b213d',local)
        for(let x=-2;x<=2;x++) for(const y of [-1,1]) {
            const b=panel+'lamp'+x+':'+y
            sphere(b,[x*.264,y*.128,.092],[.198,.198,.067],i%2?'#e0f3ff':'#fff5de',
                   {...local,glow:1,roughness:.26})
        }
    }
    light(k('rim'),[0,1.9,-4],{type:'directional',color:'#8ec2ff',intensity:1.53,parent:stage})
    light(k('fill'),[-3,1.9,1.5],{type:'directional',color:'#ffd0ab',intensity:.49,parent:stage})
}
