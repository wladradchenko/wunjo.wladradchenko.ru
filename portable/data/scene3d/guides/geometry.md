## Geometry

box(key,at,size,color,options), sphere and cylinder take XYZ arrays, full dimensions, #RRGGBB and optional {name,rotation:[x,y,z],parent,owner}. Cylinder axis Y. link(key,a,b,radius,color,options) joins endpoints. group(key,at,{name,rotation,scale:[1,1,1]}) transforms children in local space. Define a parent before its children. Set owner to an existing key to pick several parts as one.

```js
function scene({group,box,cylinder,camera,t}) {
    group('table',[0,0,0],{name:'Table',rotation:[0,45*t,0]})
    const part={parent:'table',owner:'table'}
    box('top',[0,1,0],[2,.12,1],'#db864e',part)
    for(const x of [-.8,.8]) for(const z of [-.35,.35])
        cylinder('leg/'+x+'/'+z,[x,.47,z],[.1,.94,.1],'#325672',part)
    camera([2,2,4],[0,.6,0])
}
```

Extra shapes take color and options after these arguments:
- roundedBox(key,at,size,bevel), capsule(key,start,end,radius), torus(key,at,majorRadius,minorRadius)
- lathe(key,at,[[y,xRadius,zRadius,zOffset],...]) bottom to top, Z values optional
- tube(key,points,radius), mesh(key,at,vertices,flatTriangleIndices)

Define meshes, tube paths and profiles once, then animate transforms. Maximum 65535 vertices per mesh, 200000 custom vertices total. Surface options roughness, metal and glow are constant 0..1.
light(key,at,{type:'point',color:'#ffffff',intensity:1,target:[0,0,0],range:0,angle:35}) supports point, spot and directional, angles in degrees. Up to six lights. Animate position or aim only.
