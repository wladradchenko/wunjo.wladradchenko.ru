import {Canvas,Crop,Video,Group,bezier} from 'wunjo'
import {Label,mix} from 'wunjo/ui'
import data from './data.json'
import Construction from './Construction'
import Bubbles from './Bubbles'

const curve=bezier(.25,.1,.24,1)
const k=(t,a,b)=>curve(tween(t,a,b))
const move=(a,b,t)=>a.map((v,i)=>mix(v,b[i],t))
const shots=[
  [2,4.96,.44,285,[601,91,660,780],[553,188,650,790],[.44,.92,1.55,2.18],[876,0,334,318],'Ellipse'],
  [4.96,9.44,5.12,318,[588,201,565,663],[594,215,555,635],[5.12,5.74,8.73,9.47],[1133,626,471,447],data.tool,[1144,622,377,455]],
  [17.28,20.96,18.48,381,[643,196,625,670],[578,355,599,636],[18.56,19.01,19.63,20.24],[919,0,339,305],'Pen']
]
function Editor({shot,t}) {
  const [start,end,offset,top,a,b,[enter,on,off,exit],focus,label,settle]=shot
  const time=t-start+offset, zoom=k(time,enter,on)-k(time,off,exit)
  const target=settle?move(focus,settle,k(time,on+.1,off-.14)):focus
  const view=move(move(a,b,k(t,start,end)),target,zoom)
  const y=mix(top,463,zoom)
  return <Group id="editor">
    <Crop name="editorCrop" view={view} x={25} y={y} width={1030} radius={24}>
      <Video src="media/desktop.json" time={time} width={1800} height={1080} fit="stretch"/>
    </Crop>
    <Label x={76} y={y-56} size={54} weight={700} fill="#d8fff3" opacity={tween(zoom,.46,.84)}>{label}</Label>
  </Group>
}
function Hero({t}) {
  const push=k(t,1.14,3.46)-k(t,4.37,6.24)
  return <Group id="hero" x={540} y={918} scale={mix(1.47,data.zoom,push)}>
    <Group x={13*push-418} y={-485-64*push}>
      <defs>
        <linearGradient id="fade" x2="0" y2="1">
          {[0,.13,.89,1].map((v,i)=><stop key={i} offset={v} stopColor="white" stopOpacity={i===0||i===3?0:1}/>)}
        </linearGradient>
        <mask id="soft"><rect width="840" height="960" fill="url(#fade)"/></mask>
      </defs>
      <g mask="url(#soft)">
        <Construction step="details" t={5}/>
        <Bubbles seconds={t}/>
      </g>
    </Group>
  </Group>
}
const steps=[[9.44,'glass'],[13.4,'orbit'],[20.96,'waves'],[24.84,'light'],[28.8,'details']]
export default function Scene({width,height,frame,fps}) {
  const t=frame/fps, shot=shots.find(([a,b])=>t>=a&&t<b)
  const [start,step]=steps.filter(([a])=>a<=t).pop()||[]
  return <Canvas width={width} height={height} designWidth={1080} designHeight={1920} background={data.matte}>
    {t<2 ? <Video src="media/hook.json" time={t} width={1080} height={1920}/> :
     shot ? <Editor shot={shot} t={t}/> :
     t>=32.56 ? <Hero t={t-32.56}/> :
     <Group id="art">
       <Label x={58} y={322} fill="#d8fff3" weight={700} size={52} limit={965}>{step==='orbit'?data.ellipse:data[step]}</Label>
       <Crop name="board" x={25} y={414} width={1030} radius={24} view={[67,135,702,730]}>
         <Construction step={step} t={t-start}/>
       </Crop>
     </Group>}
  </Canvas>
}
