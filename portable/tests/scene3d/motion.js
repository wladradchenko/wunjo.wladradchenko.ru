// SPDX-License-Identifier: GPL-3.0-only
// A three-second motion study. Each lane uses a different movement model.
function scene({t,box,sphere,group,actor,camera,ease,spring,inertia,follow,chain}) {
    const s=3*t
    for(const y of [2.35,0,-1.55]) {
        box('track'+y,[0,y-.08,0],[11.4,.16,1.3],'#3b5069')
        box('edge'+y,[0,y-.03,.66],[11.4,.035,.02],'#859fbb')
    }

    // A runner travels 80 cm per step. During stance the ankle stays in place.
    const step=s/.3, root=-4+.8*step, phase=step%1
    const limb=(side,lag=0)=>(step+side-lag+2)%2
    const foot=u=>curve([[0,[.099,.24]],[.6,[.099,-.24]],[1,[.54,-.52]],
        [1.42,[.42,.04]],[1.8,[.21,.36]],[2,[.099,.24]]],u)
    const ankle=side=>{
        const u=limb(side), [y,z]=foot(u)
        return [side ? .14 : -.14,y,u<=.6 ? .24-.8*u : z]
    }
    const duck=.045*Math.cos((phase-.3)*2*Math.PI)
    const hand=side=>{
        const swing=follow(v=>Math.cos(Math.PI*v),limb(side),.04)
        const arm=-.23-.59*swing, forearm=arm+1.45
        return [side ? .29 : -.29,1.42-duck-.35*(Math.cos(arm)+Math.cos(forearm)),
                .14+.35*(Math.sin(arm)+Math.sin(forearm))]
    }
    actor('runner',[root,2.35,0],{name:'Runner',color:'#23b8ec',skin:'#88e0f5',yaw:90,
        lean:.14,duck,twist:12*Math.cos(step*Math.PI),
        leftFoot:ankle(1),rightFoot:ankle(0),leftHand:hand(1),rightHand:hand(0)})

    // A rigid chair hops without a skeleton. Pivot about the lowest leg on landing.
    const hop=Math.min(3,Math.floor(s/.75)), local=s-hop*.75
    const u=clamp((local-.1)/.44), jump=4*u*(1-u)
    const tip=12*jump*(1-2*u)+9*(1-spring(0,1,local-.54,5,.38))*ease(u,'cubic','in')*(1-smooth(.69,.75,local))
    const y=.78*jump+.32*Math.abs(Math.sin(tip*Math.PI/180))
    group('chair',[-4+2*(hop+ease(u,'sine','inOut')),y,0],{name:'Chair',rotation:[tip,63,0]})
    const part={parent:'chair',owner:'chair'}
    box('seat',[0,.58,0],[.8,.12,.8],'#ffad33',part)
    box('back',[0,1,-.34],[.8,.65,.1],'#ffad33',part)
    for(const x of [-.31,.31]) for(const z of [-.28,.28])
        box('leg'+x+'/'+z,[x,.27,z],[.08,.54,.08],'#db642f',part)

    // The tail samples earlier points on the head's path and catches up on braking.
    const pathAt=v=>{
        const x=v<2.5?-3.3+2.8*v:inertia(3.7,2.8,v-2.5,5)
        return [x+.1*Math.sin(12*v),-1.26+.06*Math.sin(13*v),.18*Math.sin(6*v)]
    }
    const trail=chain(pathAt,s,15,.04,.16)
    trail.forEach((p,i)=>{
        const r=.55-.023*i
        sphere('slime'+i,p,[r*1.3,r,r],'#60d87e',{name:'Slime',owner:'slime0'})
    })
    for(const z of [-.125,.125])
        sphere('eye'+z,add(trail[0],[.25,.1,z]),[.11,.12,.09],'#13293c',{owner:'slime0'})
    camera([0,1.65,12],[0,1.3,0],32)
}
