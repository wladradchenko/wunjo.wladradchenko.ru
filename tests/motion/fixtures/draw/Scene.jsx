import {Canvas, Group, Text, Sequence, spring} from 'wunjo'
import Landscape from './Landscape'
import {reveal} from './timing'
import data from './data.json'

const font = 'Inter, Arial, sans-serif'
const stops = [150,330,560,670,770].map(n => Math.round(96+n/1.1))

function Headline({words, f, size, positions, id}) {
  const end = id === 'intro' ? reveal(f,84,116) : 0
  return <Group id={id} x={960} y={510-end*160} scale={1-.3*end} opacity={1-end}>
    {words.map((word,i) => {
      const t = spring(f-6-i*7,60,{damping:15,stiffness:120,mass:.8})
      return <Group key={i} x={positions[i]} y={size*(.34+1.1*(1-t))} rotation={(1-t)*6} opacity={Math.min(1,t*1.6)}>
        <Text text={word} font={font} size={size} fontWeight="700" letterSpacing={-.031*size}
          fill={i === words.length-1 ? data.accent : '#ffffff'}/>
      </Group>
    })}
  </Group>
}

function Steps({f}) {
  return <Group id="steps" x={92} y={270} opacity={1-reveal(f,806,830)}>
    {data.steps.map(([title,...lines],i) => {
      const start=stops[i], end=stops[i+1]
      if (f < start) return null
      const t=spring(f-start,60,{damping:15,stiffness:120,mass:.8})
      return <Group key={i} y={120*i} opacity={1-.62*reveal(f,end,end+16)}>
        <rect y="6" width="4" height="92" rx="2" fill="white" opacity=".16"/>
        <rect y="6" width="4" height={92*tween(f,start,end)} rx="2" fill={data.accent}/>
        <Text text={title} font={font} size={42} x={26} y={36+44*(1-t)}
          fontWeight="bold" letterSpacing="-1.6" fill="white" opacity={Math.min(t,1)}/>
        {lines.map((line,j) => <Text key={j} text={line} x={26} y={74+j*28} size={22}
          font={font} fill="#d6d8de" opacity={reveal(f,start+10,start+26)}/>)}
      </Group>
    })}
  </Group>
}

function Film() {
  return <>
    <defs>
      <pattern id="dots" width="28" height="28" patternUnits="userSpaceOnUse">
        <circle cx="14" cy="14" r="1.3" fill="#fff" opacity=".05"/>
      </pattern>
      {['#475dd3','#12aa61'].map((color,i) => <radialGradient key={i} id={'light'+i}>
        <stop offset="0" stopColor={color} stopOpacity={i ? .105 : .16}/>
        <stop offset="1" stopColor={color} stopOpacity="0"/>
      </radialGradient>)}
    </defs>
    <rect width="1920" height="1020" fill="url(#dots)"/>
    <circle cx="1690" cy="170" r="430" fill="url(#light0)"/>
    <circle cx="510" cy="970" r="430" fill="url(#light1)"/>
  </>
}

function Board({f}) {
  const enter=Math.min(1,spring(f,60,{damping:16,stiffness:110}))
  const exit=reveal(f,718,744)
  return <Group x={520} y={163-40*exit} originX={652.8} originY={346.8}
    scale={(.92+.08*enter)*(1-.06*exit)} opacity={enter*(1-exit)}>
    <defs><clipPath id="board"><rect width="1305.6" height="693.6" rx="14"/></clipPath></defs>
    {Array.from({length:10},(_,i)=><rect key={i} x={-i*5} y={16-i*4} rx={14+i*4}
      width={1305.6+i*10} height={693.6+i*10} fill="#000" opacity=".047"/>)}
    <g clipPath="url(#board)">
      <Group scale={.68}><Landscape f={Math.max(0,(f-8)*1.1)}/></Group>
    </g>
  </Group>
}

export default function Scene({frame, width, height, fps}) {
  // Reference animation is authored at 60 fps. Preserve seconds at other project rates.
  const f=frame*60/fps
  const fade=Math.min(tween(f,0,10),1-tween(f,925,960))
  return <Canvas width={width} height={height} designWidth={1920} designHeight={1020} background="#0b0b0c">
    <g opacity={fade}>
      <Film/>
      <Sequence frame={f} duration={116}>
        <Headline f={f} words={data.intro} size={162} positions={[-620,-140]} id="intro"/>
      </Sequence>
      <Sequence frame={f} start={88} duration={744}>{local=><Board f={local}/>}</Sequence>
      <Sequence frame={f} start={stops[0]} duration={830-stops[0]}><Steps f={f}/></Sequence>
      <Sequence frame={f} start={834}>{local=>
        <Headline f={local} words={data.outro} size={112} positions={[-834,-450,130,278]} id="outro"/>
      }</Sequence>
    </g>
  </Canvas>
}
