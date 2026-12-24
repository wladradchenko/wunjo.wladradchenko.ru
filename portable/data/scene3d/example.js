// SPDX-License-Identifier: GPL-3.0-only
function scene({aspect,actor,arena,landmarks,contact,cameraPath,params,t,sphere}) {
    // Choreograph in beats of a 75-frame reference shot, independent of output fps.
    const f=74*t,beat=(...keys)=>pulse(f,...keys),move=keys=>curve(keys,f)
    const detail=!!params.detailed,style=detail?'boxer':'plain'
    const sole=detail?.107:.099,glove=detail?.159:.135,head=detail?.243:.16
    arena('ring',{stadium:detail,radius:2.82,frontPosts:true})
    const jab=beat(4,9,10,16),block=beat(5,9,11,16),give=beat(9,13,14,20)
    const duck=beat(20,27,30,40),miss=beat(22,27,29,34)
    const hook=beat(30,35,37,41),fold=beat(36,39,40,44)
    const cross=beat(41,46,47,55),snap=beat(47,51,52,62)
    const rx=move([[0,-.97],[4,-.89],[10,-.739],[18,-.77],[27,-.71],[35,-.513],
        [42,-.71],[47,-.75],[52,-1.045],[57,-1.31],[61,-1.35],[74,-1.03]])
    const bx=move([[0,.905],[9,.879],[14,.934],[20,.8],[28,.605],[35,.654],
        [39,.73],[46,.647],[48,.58],[52,.476],[61,.315],[68,.42],[74,.37]])
    const red=[rx,0,.063*duck],blue=[bx,0,-.061*miss]
    const a={style,yaw:90,lean:.088+.094*jab+.142*duck+.142*hook-.329*snap,
        duck:move([[0,.047],[4,.135],[11,.053],[19,.098],[28,.422],[35,.256],
            [43,.038],[47,.066],[51,.029],[59,.255],[69,.068],[74,.105]]),
        twist:9+33*jab+29*hook-39*snap,sway:-.093*duck+.119*snap,
        look:[9+9*duck-36*snap,-8-35*snap,4*snap],blink:snap}
    const b={style,yaw:-90,lean:.093-.137*give+.151*miss+.154*cross+.112*fold,
        duck:.068+.028*Math.sin(.52*f)+.167*fold+.059*cross,twist:-15+53*miss-31*cross,
        look:[8-10*give+16*fold,12-8*cross,0],blink:give}
    const A=landmarks(red,a),B=landmarks(blue,b)
    const foot=(x,z,...moves)=>steps([x,sole,z],moves.map(([s,e,x,z])=>[s,e,[x,sole,z]]),f)
    // Match the two gloves, then duck under the return and strike the torso.
    const guard=add(B.head,[-.325,-.041,.117])
    const body=mix(B.hip,B.chest,.52)
    const rib=touch(body,add(body,[-1,0,.48]),glove+(detail?.149:.183))
    // Release at impact. Do not chase an opponent who is already recoiling.
    const jabEnd=touch(guard,A.chest,2*glove)
    if(f>10) jabEnd[0]=Math.min(jabEnd[0],.165)
    const lead=mix(add(A.chest,[.329-.18*snap,-.048-.258*snap,.229]),jabEnd,jab)
    const r=actor('red',red,{...a,name:'Red boxer',color:params.red||'#db203a',skin:'#bf7148',gloves:true,haircut:'curls',
        targets:{
            rightFoot:foot(-.67,.183,[2,9,-.403,.19],[21,27,-.269,.201],[47,54,-.914,.228],[60,66,-.666,.17]),
            leftFoot:foot(-1.22,-.16,[10,16,-1.04,-.17],[28,35,-.895,-.205],[40,45,-1.168,-.19],[54,59,-1.61,-.219],[66,73,-1.335,-.17]),
            rightHand:mix(lead,rib,hook),
            leftHand:add(A.chest,[.326,.053-.284*snap,-.19])
        }})
    const wind=beat(36,40,41,45)
    const aim=touch(r.head,add(r.head,[1,-.075,0]),head+glove-.003)
    if(f>47) aim[0]=Math.max(aim[0],-.385)
    const rear=add(B.chest,[-.333,.033,-.191])
    const high=[r.head[0]+.105,r.head[1]+head+glove-.04,B.chest[2]-.17]
    const u=actor('blue',blue,{...b,name:'Blue boxer',color:'#1355db',gloves:true,trim:'#ffefd3',hair:'#892f1b',tape:1,
        targets:{
            leftFoot:foot(.61,.174,[15,21,.302,.189],[39,45,.163,.246],[53,61,-.018,.244]),
            rightFoot:foot(1.161,-.173,[9,13,1.182,-.188],[21,28,.957,-.206],[45,53,.814,-.195],[61,68,.677,-.18]),
            rightHand:mix(rear,high,miss),
            leftHand:mix(mix(add(B.chest,[-.347+.06*wind,-.052+.048*wind+.164*hook,.187+.062*wind]),guard,block),aim,cross)
        }})
    if(jab===1 && block===1) contact('block',r.rightHand,u.leftHand,2*glove)
    if(hook===1) contact('body',r.rightHand,body,glove+(detail?.149:.183))
    if(cross===1) contact('counter',u.leftHand,r.head,head+glove)
    for(const [key,pose] of [['red',r],['blue',u]]) for(const side of ['leftFoot','rightFoot']) {
        const [x,y,z]=pose[side]
        sphere(key+side+'Shadow',[x,.001,z],[.474,.001,.271],'#132341',{owner:key})
    }
    // Stay on the same side of the action. Tighten at impact and follow the fall.
    cameraPath([
        [0,[-2.146,1.38,3.24],[0,.981,0],39,0],
        [10,[-.939,1.54,2.314],[.094,1.292,0],39,-2],
        [19,[.012,1.18,3.36],[0,.968,0],39,0],
        [28,[1.51,.798,2.89],[-.112,.989,0],39,4],
        [36,[.812,.945,2.362],[.015,1.128,0],39,1],
        [41,[.51,1.203,2.336],[0,1.157,0],39,-1],
        [47,[-.115,1.636,1.697],[-.183,1.376,0],39,-4],
        [50,[-.271,1.493,1.912],[-.499,1.351,0],39,3],
        [58,[-1.783,.95,3.422],[-.527,.895,0],39,1],
        [74,[-2.251,1.304,3.28],[-.297,.955,0],39,0]
    ].map(([time,eye,focus,fov,roll])=>[
        time,mix(focus,eye,Math.max(1,1.39/aspect)),focus,fov,roll
    ]),f)
}
