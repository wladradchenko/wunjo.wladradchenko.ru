## Motion

Plan anticipation, acceleration, impact lasting one or two sampled frames, delayed reaction and recovery. Use shared times for related paths. Keep time units consistent per call, with strictly increasing key times. Use frame for exact beats or t for duration-independent animation.

Opt in via scene({ease,spring,inertia,follow,chain,...}). All are independent of playback history.
- ease(t,kind='sine',direction='auto',shape) maps 0..1. constant, linear, bezier (optional shape [x1,y1,x2,y2], x in 0..1) ignore direction. sine, quad, cubic, quart, quint, expo, circ default to 'in'. back (shape=overshoot), bounce, elastic (shape=period, default .3) default to 'out'. Override with 'in', 'out' or 'inOut'. Back and elastic can overshoot.
- spring(from,to,elapsed,hz=2,damping=.5) starts at rest. Damping 0 oscillates, 1 settles without overshoot. inertia(start,velocity,elapsed,drag=4) coasts, drag 0 keeps speed. Both take scalars or matching vectors. Use elapsed=time-startSeconds, velocity per second. Before start they hold the initial value.
- follow(track,t,delay) samples a function or curve keys at t-delay. Keys hold at the ends. Functions receive negative times too.
- chain(track,t,count,delay,maxLength) returns count XYZ points sampled at t, t-delay, etc. Optional maximum neighbour distance allows compression. Give the track a lead-in to start extended.

Global helpers work without destructuring:
- curve([[time,value],...],t) smoothly interpolates numbers or vectors without overshoot. path(keys,t,ease=false) is linear or eases each segment.
- pulse(t,start,peak,release,end) gives a smooth 0-1-0 beat. smooth(start,end,t), clamp(x) to 0..1, mix(a,b,k), arc(start,end,t,height) with t in 0..1.
- steps(initial,[[liftTime,landTime,nextPoint,liftHeight],...],t) holds a world point between steps. Alternate feet or supports. Transfer weight before lifting. Keep one planted while grounded.
- add(a,b), sub(a,b), mul(vector,k), dot(a,b), cross(a,b), unit(vector).

```js
function scene({t,sphere,camera,ease}) {
    const p=[2*t-1,.25+1.2*(1-ease(t,'bounce')),0]
    sphere('ball',p,[.5,.5,.5],'#ef7a32',{name:'Ball'})
    camera([0,1,5],[0,.8,0])
}
```
