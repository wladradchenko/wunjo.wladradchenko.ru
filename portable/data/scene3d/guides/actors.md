## Actors

actor(key,feetPosition,options) draws a 1.9 m mannequin facing +Z. Yaw 90 faces +X. Options include name, color, skin, yaw, height (uniform scale), gloves:true, stride (-1..1), twist (shoulder turn), lean (chest forward in metres), sway (sideways), duck (metres), chin (head forward), look:[pitch,yaw,roll]. Keep targets:{} present every frame when using sway to keep the rig layout stable.

leftHand, rightHand, leftFoot, rightFoot are actor-local XYZ. Right is negative local X. targets overrides individual endpoints in WORLD space. Default shoulders at 1.42-duck, reach .70, glove forward radius .135, head radius .16, ankle height .099. landmarks(at,options) predicts world head, chest and hip. actor returns those plus all four solved world endpoints after IK. Use interaction for hits or handoffs.

```js
function scene({actor,camera,t}) {
    const lift=pulse(t,.1,.4,.65,.95)
    actor('host',[0,0,0],{name:'Host',targets:{leftHand:[.52,1.06+.79*lift,.15]}})
    camera([0,1.3,4])
}
```

Leave free hands unspecified for a relaxed arm swing. For running, swing each hand opposite the foot on its side. Use an arc around the shoulder and keep the forearm pointing forward during the backswing. A wrist target far behind the torso can force an awkward elbow even when reachable. For guards check the facing direction: local +Z points toward world -X at yaw -90.

For nonhuman rigs use groups and links with custom endpoints and steps, e.g. table legs with separate world foot paths.
Optional style:'sport' or 'boxer' adds skin, hair, haircut ('crop','curls','bald'), shirt, gloves and trim. Shoulders at 1.245-duck, reach .732, glove radius .159, head .243, ankle .107. arena(key,{stadium:false,radius:2.8}) adds a training ring, stadium:true adds spectators and lights. The examples shot supports params.detailed=true.
