import {Group,Blur,Crop,Picture,spring} from 'wunjo'
import {Film,Headline,Label,Button,rise,mix,smooth,measure} from 'wunjo/ui'
import Composer,{chips} from './Composer'
import Editor,{box} from './Editor'
import data from './data.json'

const pink=data.pink
const widths=chips.map(([label])=>measure(label,24)+40)
const start=960-(widths.reduce((a,b)=>a+b,0)+14*(widths.length-1))/2
function Chips({f}){
  return chips.map(([label,color,name,land],i)=>{
    if(f<292||f>474+land)return null
    const [x,y,w,h]=box(name), angle=i*2*Math.PI/5+f/90
    const lift=rise(f,326,364), fly=rise(f,404+5*i,470+land,smooth)
    const s=spring(f-292-i*4,60,{damping:20,stiffness:180})
    const bw=widths[i], center=start+widths.slice(0,i).reduce((a,b)=>a+b+14,0)+bw/2
    return <Group key={i} scale={s*(1-fly*.45)} rotation={Math.sin(Math.PI*fly)*(i%2?8:-8)}
      x={mix(mix(center,960+Math.cos(angle)*620,lift),x+w/2,fly)}
      y={mix(mix(760,520+Math.sin(angle)*266,lift),y+h/2,fly)-Math.sin(Math.PI*fly)*120}>
      {s>0&&fly<1&&<Blur name={'chipGlow'+i} radius={14}>
        <rect x={-bw/2} y={-25} width={bw} height={50} rx={25} fill={color} opacity={.3*(1-fly)}/>
      </Blur>}
      <Button x={-bw/2} y={-25} w={bw} h={50} fill="white" stroke={color} color={color} size={24}>{label}</Button>
    </Group>
  })
}
function Result({f}){
  const a=spring(f-732,60,{damping:20,stiffness:70})
  return <Group id="result" opacity={Math.min(1,a*1.3)}>
    <Crop name="resultCrop" x={980} y={100+120*(1-a)} width={820} height={820} radius={28}>
      <Group originX={451} originY={533} scale={1.12-.12*tween(f,732,960)}>
        <Picture src="media/real.json" width={820} height={820}/>
      </Group>
    </Crop>
    <Headline f={f} at={758} x={512} y={428} max={738} text={data.outro} size={190} accent={pink}/>
    <Label x={140} y={550} size={30} limit={785} fill="#999" opacity={rise(f,788,818)}>{data.sub}</Label>
  </Group>
}
export default function Scene({width,height,fps,frame}) {
  const f=frame*60/fps
  return <Film width={width} height={height} f={f} head={data.head} start={104} end={990} size={200} glow={pink}>
    {f<356&&<Composer f={f}/>}
    {f>=354&&f<450&&<g opacity={1-rise(f,416,450)}><Headline id="middle" f={f} at={354} text={data.middle} accent={pink} size={200}/></g>}
    {f>=424&&f<762&&<Editor f={f}/>}
    <Chips f={f}/>
    {f>=732&&<Result f={f}/>}
  </Film>
}
