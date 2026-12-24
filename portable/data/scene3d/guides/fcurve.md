## F-Curves

Use scene({frame,fcurve}). fcurve(keys,frame,mods=[]) samples a scalar at an integer or fractional frame. Keys are [frame,value,kind='linear',direction='auto',shape] in increasing order. Each key controls the segment to its right using ease from motion. Ends hold. Use one curve per axis.

```js
function scene({frame,fcurve,box,camera}) {
    const x=fcurve([[0,-1,'sine','inOut'],[12,1]],frame,
        [{type:'CYCLES',mode_after:'MIRROR'},{type:'NOISE',scale:4,strength:.08}])
    box('cart',[x,0,0],[.6,.5,.4],'#ec8025',{name:'Cart'})
    camera([0,1,5],[0,0,0])
}
```

Each mod takes type, optional influence (0..1), mute, range:[start,end], blend_in and blend_out (frames). Time transforms run in reverse order, then values in list order. CYCLES or SMOOTH must be first, choose one.
- GENERATOR coefficients:[constant,linear,quadratic,...] or mode:'POLYNOMIAL_FACTORISED' with [a,b,...] pairs for factors a*frame+b.
- FNGENERATOR function_type SIN, COS, TAN, SINC, LN or SQRT on frame*phase_multiplier+phase_offset, then amplitude and value_offset. Both generators accept use_additive:true.
- ENVELOPE points:[[frame,min,max],...] linearly remap the input range reference_value plus default_min and default_max (defaults 0,-1,1).
- CYCLES mode_before and mode_after NONE, REPEAT, REPEAT_OFFSET or MIRROR. cycles_before and cycles_after 0 for unlimited.
- NOISE scale, strength, phase, offset, depth, roughness, lacunarity, blend_type REPLACE, ADD, SUBTRACT or MULTIPLY. Deterministic modern Perlin noise.
- LIMITS min_x/max_x bound time, min_y/max_y bound values. Omit unused bounds.
- STEPPED frame_step and frame_offset hold samples.
- SMOOTH Gaussian sigma=.33, filter_width=6 (radius 1..32 frames). Wider filters cost more.
