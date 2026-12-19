import {Group,spring} from 'wunjo'
import {Label,measure,rise} from 'wunjo/ui'
import Mark from './Mark'
import data from './data.json'

const accent='#099c6a', border='#e4e6ea'
export const chips=[
  [data.first+' '+data.second,data.pink,'party',70],['фото','#68b9f6','photo',118],
  [data.tag,data.pink,'tag',148],['23:00-06:00',accent,'bar',170],[data.date,accent,'bar',176]
]
const parts=[[data.prompt+' '],chips[0],[' и '],chips[2],[', '],chips[1],[' двух друзей, '],chips[3],[' и '],chips[4],['.']]
const length=parts.reduce((n,[str])=>n+str.length,0)
const size=33, spacing=-.33
const width=str=>measure(str,size,400,spacing)

function Prompt({f}) {
  const typed=Math.round(tween(f,140,284)*length), on=rise(f,292,306)
  // Position the text and its highlight from the same advances, including spaces.
  let left=typed, x=34, y=112
  const runs=[]
  for(const [str,color] of parts) {
    if(left<=0)break
    const visible=str.slice(0,left)
    left-=str.length
    for(const word of color?[visible]:visible.split(/( +)/)) {
      if(!word)continue
      const w=width(word)
      if(x+w>1184){x=34; y+=48}
      if(x===34&&!word.trim())continue
      if(word.trim())runs.push({word,x,y,w,color})
      x+=w
    }
  }
  return <>
    {runs.map(({word,x,y,w,color},i)=><Group key={i} x={x} y={y}>
      {color&&<rect x={-4} y={-21} width={w+8} height={42} rx={8}
        fill={color} fillOpacity={.22*on} stroke={color} strokeWidth={1.5} strokeOpacity={.55*on}/>}
      <Label size={size} letterSpacing={spacing} fill={color&&on>.5?color:'#1f2328'}>{word}</Label>
    </Group>)}
    {typed<length&&(typed||Math.floor(f/28)%2===0)?<rect x={x+3} y={y-19} width={3} height={38} fill={accent}/>:null}
  </>
}

export default function Composer({f}) {
  const enter=spring(f-104,60,{damping:20,stiffness:90}), exit=rise(f,326,356)
  const tilt=1-tween(f,104,326), pulse=tween(f,306,336)
  return <Group id="composer" x={965-260*exit} y={500} rotation={-.7-6*tilt} opacity={enter*(1-exit)} scale={.81+.19*enter-.12*exit}>
    <g transform={`skewX(${-1-8*tilt}) scale(1 ${.97-.09*tilt}) translate(-620 -175)`}>
      <rect width={1240} height={350} fill="white" rx={26}/>
      <Mark x={34} y={36} size={22}/>
      <Label x={68} y={47} size={19} weight={700}>Wunjo</Label>
      <Label x={144} y={47} size={19} fill="#6b7280">Агент</Label>
      <rect x={1130} y={28} width={76} height={38} rx={9} fill="none" stroke={border}/>
      <Label x={1168} y={47} center size={19} fill="#6b7280">MCP</Label>
      <Prompt f={f}/>
      <rect x={34} y={272} width={46} height={46} rx={12} fill="none" stroke={border}/>
      <path d="M50 295h14 M57 288v14" stroke="#77808a" strokeWidth={2} strokeLinecap="round"/>
      <Group x={1142} y={263} originX={32} originY={32} scale={1-.12*Math.sin(Math.PI*tween(f,306,320))}>
        <rect x={-25*pulse} y={-25*pulse} width={64+50*pulse} height={64+50*pulse} rx={17+25*pulse} fill={accent} opacity={.2*(1-pulse)}/>
        <rect width={64} height={64} rx={17} fill={accent}/>
        <path d="M32 43V21m-9 9 9-9 9 9" fill="none" stroke="white" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round"/>
      </Group>
    </g>
  </Group>
}
