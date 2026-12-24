## Math

Use scene({math,vector}) with Blender 5.3 Math and Vector Math operation IDs. Inputs follow socket order. Trig uses radians. Use ordinary JS arithmetic where shorter.

math(op,x,y,z) takes numbers, omit unused inputs.
- ADD SUBTRACT MULTIPLY DIVIDE MULTIPLY_ADD POWER LOGARITHM SQRT INVERSE_SQRT ABSOLUTE EXPONENT
- MINIMUM MAXIMUM LESS_THAN GREATER_THAN SIGN COMPARE (z=tolerance) SMOOTH_MIN SMOOTH_MAX (z=distance)
- ROUND FLOOR CEIL TRUNC FRACT MODULO FLOORED_MODULO WRAP (x,max,min) SNAP PINGPONG
- SINE COSINE TANGENT ARCSINE ARCCOSINE ARCTANGENT ARCTAN2 SINH COSH TANH RADIANS DEGREES

vector(op,a,b,c) takes XYZ arrays, omit unused inputs.
- ADD SUBTRACT MULTIPLY DIVIDE MULTIPLY_ADD POWER ABSOLUTE SIGN MINIMUM MAXIMUM ROUND FLOOR CEIL FRACTION MODULO WRAP SNAP SINE COSINE TANGENT operate componentwise.
- CROSS_PRODUCT PROJECT REFLECT REFRACT (incident,normal,scalar IOR) FACEFORWARD (normal,incident,reference) SCALE (a,scalar) NORMALIZE
- DOT_PRODUCT DISTANCE LENGTH return numbers.

```js
function scene({t,math,vector,sphere,camera}) {
    const p=vector('SCALE',[1,.4,0],math('PINGPONG',4*t,2)-1)
    sphere('marker',p,[.3,.3,.3],'#79cef2',{name:'Marker'})
    camera([0,0,5],[0,0,0])
}
```
