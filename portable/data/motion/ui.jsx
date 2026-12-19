// SPDX-License-Identifier: GPL-3.0-only
import React from 'react'
import {Group, Canvas, Text, spring, bezier} from './graphics'
import metrics from './inter-widths.json'

// Inter advances (in em), sampled from the bundled font for Latin and Cyrillic.
export const measure = (str,size,weight=700,spacing=0) => Array.from(String(str))
  .reduce((sum,c)=>sum+(metrics[weight>=600?700:400][c] ?? .58)*size+spacing,0)
export const mix = (a,b,t) => a+(b-a)*t
export const out = bezier(.22,1,.36,1)
export const smooth = bezier(.65,0,.35,1)
export const rise = (f,a,b,curve=out) => curve(tween(f,a,b))
export function track(f, keys, curve=smooth) {
  const i = keys.findIndex(k=>k[0]>=f)
  if (i<=0) return keys[i<0 ? keys.length-1 : 0].slice(1)
  const prev=keys[i-1], t=rise(f,prev[0],keys[i][0],curve)
  return keys[i].slice(1).map((v,j)=>mix(prev[j+1],v,t))
}
export function wrap(str,width,size,weight=400) {
  const lines=[]
  for(const word of str.split(' ')) {
    const i=lines.length-1
    if(i<0 || measure(lines[i]+' '+word,size,weight)>width) lines.push(word)
    else lines[i]+=' '+word
  }
  return lines
}
export function Label({x=0,y=0,size=22,weight=400,fill='#1f2328',center=false,limit,children,...rest}) {
  const natural=measure(children,size,weight)
  const fit=limit && natural>limit ? size*limit/natural : size
  return <Text font="Inter, sans-serif" x={x} y={y+fit*.34} fontWeight={weight} size={fit}
    fill={fill} textAnchor={center?'middle':'start'} {...rest}>{children}</Text>
}
export function Button({x=0,y=0,w,h=48,r=h/2,fill='#12aa61',color='white',size=20,children,id,stroke}) {
  return <Group x={x} y={y} id={id}>
    <rect width={w} height={h} rx={r} fill={fill} stroke={stroke} strokeWidth={2}/>
    <Label x={w/2} y={h/2} center size={size} weight={700} fill={color} limit={w-14}>{children}</Label>
  </Group>
}
export function Cursor({f,keys,name,color,clicks=[],id}) {
  if(f<keys[0][0] || f>keys[keys.length-1][0]) return null
  const [x,y]=track(f,keys)
  const hit=clicks.find(at=>f>=at && f<at+22)
  const t=hit===undefined?1:(f-hit)/22
  return <Group x={x} y={y} id={id} scale={1-.19*Math.sin(Math.PI*t)}>
    {t<1 && <circle r={10+t*43} stroke={color} strokeWidth={4} opacity={1-t} fill="none"/>}
    <path d="M0 0L11 36L18 21L34 15Z" fill={color} stroke="white" strokeWidth={2} strokeLinejoin="round"/>
    <Button x={22} y={28} w={measure(name,18)+26} h={32} r={7} fill={color} size={18}>{name}</Button>
  </Group>
}
export function Selection({x,y,w,h,color='#12aa61',label}) {
  return <Group x={x} y={y}>
    <rect width={w} height={h} stroke={color} strokeWidth={2.5} fill="none"/>
    {[[0,0],[w,0],[w,h],[0,h]].map(([a,b],i)=>
      <rect key={i} x={a-4} y={b-4} width={8} height={8} fill="white" stroke={color} strokeWidth={2}/>)}
    {label && <Button y={-27} h={23} w={measure(label,14)+18} r={4} size={14} fill={color}>{label}</Button>}
  </Group>
}
export function Headline({f,at=6,text,accent='#12aa61',size=170,x=960,y=510,max=1720,id}) {
  const words=text.split(' '), widths=words.map(w=>measure(w,1,700,-.045))
  const advance=widths.reduce((v,w)=>v+w,0)+.21*(words.length-1)
  const s=Math.min(size,max/advance)
  let pos=-advance/2
  return <Group x={x} y={y} id={id}>
    {words.map((word,i)=>{
      const t=spring(f-at-7*i,60,{damping:15,stiffness:120,mass:.8})
      const left=pos*s
      pos+=widths[i]+.21
      return <Group key={i} x={left} y={(1-t)*1.1*s} rotation={6*(1-t)} opacity={Math.min(1,t*1.6)}>
        <Label size={s} weight={700} letterSpacing={-.045*s} fill={i===words.length-1?accent:'white'}>{word}</Label>
      </Group>
    })}
  </Group>
}
export function Film({width,height,f,head,outro,start=96,end=840,accent,glow='#12aa61',size=170,children,keep=false}) {
  const leave=rise(f,start-10,start+22)
  const enter=Math.min(1,spring(f-start,60,{damping:16,stiffness:110}))
  const exit=rise(f,end-14,end+12)
  return <Canvas width={width} height={height} designWidth={1920} designHeight={1020} background="#0b0b0c">
    <g opacity={Math.min(tween(f,0,10),1-tween(f,925,960))}>
      <defs>
        <pattern id="dots" width="28" height="28" patternUnits="userSpaceOnUse">
          <circle cx="14" cy="14" r="1.3" fill="white" opacity=".05"/>
        </pattern>
        {['#475dd3',glow].map((color,i)=><radialGradient key={i} id={'glow'+i}>
          <stop stopColor={color} stopOpacity={i?.12:.2}/><stop offset="1" stopColor={color} stopOpacity="0"/>
        </radialGradient>)}
      </defs>
      <rect width={1920} height={1020} fill="url(#dots)"/>
      <circle cx="1690" cy="170" r="430" fill="url(#glow0)"/>
      <circle cx="510" cy="970" r="430" fill="url(#glow1)"/>
      {leave<1 && <Group originX={960} originY={510} y={-160*leave} scale={1-.3*leave} opacity={1-leave}>
        <Headline id="head" f={f} text={head} size={size} accent={accent}/>
      </Group>}
      {enter>0 && (exit<1 || keep) && <g opacity={enter*(1-(keep?.72:1)*exit)}>{children}</g>}
      {outro && f>=end && <Headline id="outro" f={f} at={end+6} text={outro} size={size} accent={accent}/>}
    </g>
  </Canvas>
}
