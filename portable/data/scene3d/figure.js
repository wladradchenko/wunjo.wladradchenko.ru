// SPDX-License-Identifier: GPL-3.0-only
// Equal-length two-bone IK. Clamp the target instead of stretching the arm.
function stageJoint(a,target,pole,length) {
    const v=sub(target,a),d=Math.min(length*2-.0001,Math.max(.0001,Math.hypot(...v)))
    const axis=Math.hypot(...v)<.0001?[0,-1,0]:unit(v)
    const end=add(a,mul(axis,d))
    let bend=sub(pole,mul(axis,dot(axis,pole)))
    if(Math.hypot(...bend)<.0001) bend=cross(axis,Math.abs(axis[0])<.9?[1,0,0]:[0,1,0])
    return [add(mix(a,end,.5),mul(unit(bend),Math.sqrt(length*length-d*d/4))),end]
}

// Swing a reference elbow plane with the shoulder-to-wrist direction.
// A fixed pole becomes parallel to the arm during a backswing, making
// its projection change sign and flipping the elbow across the wrist.
function stageArm(shoulder,target,side,h,stride,length) {
    const swing=.12-.5*h*stride
    const rest=add(shoulder,[h*.07,-1.92*length*Math.cos(swing),1.92*length*Math.sin(swing)])
    const hand=target(side+'Hand',rest)
    const axis=unit(sub(hand,shoulder))
    const s=Math.SQRT1_2
    const reference=[0,-s,s], bend=[.29*h,-s,-s]
    // As the hand rises above the guard or moves behind the shoulder,
    // open the elbow to the side. This also avoids the undefined shortest
    // rotation when the arm points opposite the reference direction.
    const raised=smooth(0,.6,axis[1]-.65*axis[2])
    let pole=[h,0,0]
    if(raised<1) {
        const swingAxis=add(reference,axis)
        const transported=sub(bend,mul(swingAxis,dot(bend,axis)/(1+dot(reference,axis))))
        pole=mix(transported,pole,raised)
    }
    return stageJoint(shoulder,hand,pole,length)
}

function stageFigure(api,id,at,o) {
    const {sphere,group,lathe,capsule,roundedBox,link,tube}=api
    const {name=id,yaw=0,lean=0,duck=0,twist=0,sway=0,stride=0}=o
    const {color='#1858d1',skin='#c77544',hair='#291827',trim='#ffcc59',haircut='crop'}=o
    const {gloves=o.style==='boxer',shirt=o.style!=='boxer',blink=0}=o
    const {scale,target:goal,hip,chest,head:chin,world,pose}=stageRig(at,o)
    const part={parent:id,owner:id},key=s=>id+'/'+s
    const ink='#1c1220',white='#fff3dc',silk={roughness:.36},gold={roughness:.28,metal:.38}
    group(id,at,{name,rotation:[0,yaw,0],scale:[scale,scale,scale]})
    const ball=(s,p,size,c,opts={})=>sphere(key(s),p,size,c,{...part,...opts})
    const cut=(s,a,b,r,c,opts={})=>capsule(key(s),a,b,r,c,{...part,...opts})
    const body=(s,p,rows,c,opts={})=>lathe(key(s),p,rows,c,{...part,...opts})
    const joint=(s,p,r)=>group(key(s),p,{...part,rotation:r})
    const pitch=Math.atan2(lean,.46)/rad,bank=-Math.atan2(sway,.46)/rad
    joint('spine',hip,[pitch,twist*.55,bank])
    body('torso',[0,0,0],[[0,.11,.09],[.1,.164,.125],[.22,.173,.123],[.36,.232,.155],
         [.44,.25,.161],[.48,.212,.13],[.528,.092,.087],[.53,0]],shirt?color:skin,
         {parent:key('spine'),scale:[1,Math.hypot(.46,sway,lean)/.46,1]})
    cut('neck',add(chest,[0,-.04,0]),add(chin,[0,-.125,0]),.092,skin)
    body('shorts',hip,[[-.115,0],[-.1,.176,.135],[-.035,.211,.164],[.091,.178,.137],[.1,0]],color,silk)
    body('belt',hip,[[.052,.174,.145],[.06,.21,.159],[.123,.204,.172],[.129,.15,.13]],trim,gold)
    body('piping',hip,[[.073,.212,.165],[.087,.21,.168]],color)
    roundedBox(key('badge'),add(hip,[0,.096,.175]),[.091,.069,.018],.008,white,part)
    // All features follow the head. Positive X rotation tucks the chin.
    joint('head',chin,o.look||[8,0,0])
    const head={parent:key('head')}
    const face=(s,p,size,c,opts={})=>ball(s,p,size,c,{...head,...opts})
    body('jaw',[0,0,0],[[-.247,0,0,.062],[-.233,.102,.108,.055],[-.19,.189,.178,.032],
         [-.116,.243,.218,.012],[0,.263,.249],[.107,.249,.24],[.186,.208,.206],
         [.25,.125,.132],[.27,0]],skin,head)
    face('nose',[0,-.085,.242],[.072,.074,.079],skin)
    tube(key('mouth'),[[-.063,-.162,.207],[-.026,-.151,.219],[.026,-.151,.219],[.063,-.162,.207]],
         [.003,.009,.009,.003],ink,{...part,...head})
    for(const h of [-1,1]) {
        const k=h<0?'right':'left',tilt=[0,h*24,0],open=Math.max(.04,1-blink)
        face(k+'Ear',[h*.248,-.048,-.011],[.095,.135,.088],skin)
        face(k+'EarFold',[h*.283,-.047,.002],[.027,.074,.046],o.ear||'#a54b36')
        face(k+'Eye',[h*.109,-.041,.215],[.106,.126*open,.043],white,{rotation:tilt})
        face(k+'Iris',[h*.099,-.045,.236],[.059,.098*open,.028],ink,{rotation:tilt})
        face(k+'Glint',[h*.097,-.022,.251],[.019,.019*open,.012],white,{glow:.6})
        cut(k+'Brow',[h*.033,.002,.248],[h*.178,.067,.18],.023,hair,head)
        if(o.tape && h===o.tape)
            roundedBox(key('tape'),[h*.188,-.123,.151],[.091,.028,.016],.007,white,
                       {...part,...head,rotation:[0,h*44,h*19]})
    }
    if(haircut!=='bald') {
        face('hair',[0,.126,-.054],[.562,.416,.51],hair)
        face('nape',[0,.033,-.154],[.452,.358,.267],hair)
        if(haircut==='curls') {
            for(let j=0;j<2;j++) for(let i=0;i<10;i++) {
                const a=.2*j+i*Math.PI/5, r=.22-.069*j
                face('curl'+j+i,[r*Math.cos(a),.136+.114*j+.018*Math.sin(3*a),r*Math.sin(a)-.01],
                     [.177,.17,.178],hair,{roughness:.49})
            }
        } else {
            for(let i=-2;i<=2;i++)
                face('tuft'+i,[i*.086,.211-.014*i*i,.099],[.161,.267,.378],hair,
                     {rotation:[-21,12,19],roughness:.45})
        }
    }
    for(const h of [-1,1]) {
        const k=h<0?'right':'left'
        const shoulder=add(chest,[h*.22*Math.cos(twist*rad),0,-h*.22*Math.sin(twist*rad)])
        const [elbow,wrist]=stageArm(shoulder,goal,k,h,stride,.366)
        pose[k+'Hand']=world(wrist)
        ball(k+'Shoulder',shoulder,[.24,.24,.24],shirt?color:skin)
        cut(k+'Arm',shoulder,elbow,.087,skin)
        if(shirt) cut(k+'Sleeve',shoulder,mix(shoulder,elbow,.29),.104,color)
        cut(k+'Forearm',elbow,mix(elbow,wrist,.86),.077,skin)
        if(gloves) {
            const dir=unit(sub(wrist,elbow))
            const along=d=>add(wrist,mul(dir,-d))
            const cuff=(s,a,b,r,c)=>link(key(k+s),along(a),along(b),r,c,{...part,...silk})
            cuff('Cuff',.238,.088,.101,color)
            cuff('Wrap',.235,.196,.104,white)
            cuff('Edge',.197,.181,.106,trim)
            cuff('Welt',.132,.116,.108,ink)
            ball(k+'Glove',wrist,[.288,.303,.319],color,{roughness:.285})
            ball(k+'Thumb',add(along(.055),[-h*.104,-.022,.031]),[.136,.149,.184],color,silk)
        } else {
            ball(k+'Hand',wrist,[.113,.166,.14],skin)
            ball(k+'Thumb',add(wrist,[-h*.041,0,.046]),[.061,.092,.063],skin)
        }
        const socket=add(hip,[h*.113,0,0])
        const target=goal(k+'Foot',[h*.16,.107,h*.285*stride])
        const [knee,ankle]=stageJoint(socket,target,[h*.25,0,1],.395)
        pose[k+'Foot']=world(ankle)
        cut(k+'Thigh',mix(socket,knee,.43),knee,.099,skin)
        cut(k+'Calf',knee,mix(knee,ankle,.78),.081,skin)
        const thigh=(s,a,b,r,c)=>link(key(k+s),mix(socket,knee,a),mix(socket,knee,b),r,c,{...part,...silk})
        ball(k+'Hip',socket,[.229,.216,.247],color,silk)
        thigh('Shorts',.014,.59,.122,color)
        thigh('Hem',.54,.595,.126,trim)
        const sock=(s,a,b,r,c)=>link(key(k+s),mix(ankle,knee,a),mix(ankle,knee,b),r,c,part)
        sock('Sock',0,.389,.087,white)
        sock('Stripe',.28,.317,.089,color)
        sock('Boot',0,.214,.098,color)
        joint(k+'Shoe',ankle,[o[k+'Heel']||0,h*10,0])
        const boot={...part,parent:key(k+'Shoe')}
        roundedBox(key(k+'Sole'),[0,-.077,.056],[.214,.061,.351],.027,trim,boot)
        ball(k+'Toe',[0,-.022,.055],[.212,.171,.348],color,{...boot,...silk})
        for(let i=0;i<3;i++) cut(k+'Lace'+i,[-.043,.048-i*.013,.091+i*.032],
                        [.043,.048-i*.013,.091+i*.032],.009,white,boot)
    }
    return pose
}
