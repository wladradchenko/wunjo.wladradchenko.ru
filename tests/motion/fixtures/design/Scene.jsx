import {Group,Crop,Blur,spring} from 'wunjo'
import {Film,Label,Button,Cursor,rise} from 'wunjo/ui'
import {Discover,Species,Quiz,btnText} from './Phones'
import data from './data.json'

const green='#12aa61',purple='#8b5cf6',orange='#f59e0b'
function Panels({f}){
  const k=d=>spring(f-140-d,60,{damping:16,stiffness:90,mass:.9})*(1-rise(f,750+d,790+d))
  const list=[data.discover,'Карточка','Места обитания','Вид','Главное фото','Кнопка','Задание дня','Заголовок','Ответы']
  const active=[null,null,f>=286&&f<424&&purple,null,null,f>=252&&f<708&&green,null,f>=304&&f<486&&orange,f>=486&&f<566&&orange]
  return <>
    <g data-element="panel" transform={`translate(96 72) scale(${k(0)} 1)`}>
      <rect width={300} height={396} rx={18} fill="white"/>
      <Label x={18} y={31} size={18} weight={700} limit={267}>{data.file}</Label>
      {list.map((s,i)=>{
        const nested=!!(i%3), c=active[i]
        return <Group key={i} x={18} y={57+i*36}>
          {c&&<rect width={264} height={34} rx={8} fill={c} opacity={.2}/>}
          <rect x={nested?28:10} y={11} width={12} height={13} rx={2} stroke={c||'#707880'} fill="none"/>
          <Label x={nested?51:33} y={17} size={16} weight={nested?400:700}>{s}</Label>
          {c&&<circle cx={245} cy={17} r={5} fill={c}/>}
        </Group>
      })}
    </g>
    <g transform={`translate(1824 72) scale(${k(8)} 1) translate(-280 0)`}>
      <rect width={280} height={290} rx={18} fill="white"/>
      <Label x={18} y={34} size={18} weight={700}>Кнопка</Label>
      {[green,purple,orange].map((c,i)=><Button key={i} x={184+i*27} y={20} h={29} w={29} fill={c} size={14}>{'ВАМ'[i]}</Button>)}
      {['W','H','Текст'].map((s,i)=><Group key={i} x={19} y={[66,112,242][i]}>
        <Label y={15} size={15} fill="#727884">{s}</Label>
        <rect x={44} width={199} height={30} rx={7} fill="#eee"/>
        <Label x={54} y={15} size={15} limit={180}>{['342','56',btnText(f)][i]}</Label>
      </Group>)}
      <Label x={19} y={165} size={14} fill="#737983">ЗАЛИВКА</Label>
      {['#c6f432',data.color,'#50baff','#ff5a5f','white'].map((c,i)=>
        <rect key={i} x={19+i*39} y={185} width={33} height={33} rx={8} fill={c} stroke={i===(f>=304?1:0)?green:'#ddd'} strokeWidth={2}/>)}
    </g>
  </>
}
function Pointers({f}){
  const resolved=rise(f,648,672), s=spring(f-508,60,{damping:14,stiffness:150})
  return <>
    {f>508&&f<672&&<Group id="comment" x={819} y={685} opacity={1-resolved} scale={s}>
      <rect y={6} width={307} height={95} rx={16} fill="black" opacity=".25"/>
      <rect width={307} height={95} rx={16} fill="white"/>
      <Button x={13} y={12} w={29} h={29} fill={purple} size={14}>А</Button>
      <Label x={51} y={26} size={15} weight={700}>Анна</Label>
      <Label x={109} y={26} size={13} fill="#777">только что</Label>
      <path d="M261 25l5 5 10-12" fill="none" stroke={green} strokeWidth={3}/>
      <Label x={15} y={64} size={16} limit={276}>{data.comment.slice(0,Math.round(tween(f,520,584)*data.comment.length))}</Label>
    </Group>}
    <Group x={819} y={725} opacity={rise(f,664,678)*(1-rise(f,738,758))}>
      <rect width={120} height={40} rx={13} fill="white"/>
      <path d="M13 20l5 5 11-11" fill="none" stroke={green} strokeWidth={3} strokeLinecap="round"/>
      <Label x={38} y={20} size={16} weight={700} fill={green}>Решено</Label>
    </Group>
    <Cursor f={f} name="Влад" color={green} clicks={[252,304,374,648]}
      keys={[[190,1500,1040],[246,1000,817],[300,1616,272],[340,980,813],[600,990,829],[640,1087,719],[720,1149,845],[810,1150,1010]]}/>
    <Cursor f={f} name="Анна" color={purple} clicks={[286,508]}
      keys={[[210,380,1010],[292,543,617],[384,729,617],[500,833,755],[600,759,655],[800,759,685]]}/>
    <Cursor f={f} name="Макс" color={orange} clicks={[304,486]}
      keys={[[230,1560,140],[298,1324,283],[480,1364,700],[600,1394,746],[800,1394,746]]}/>
  </>
}
export default function Scene({frame,fps,width,height}) {
  const f=frame*60/fps, end=rise(f,770,810)
  return <Film width={width} height={height} f={f} start={112} end={783} head={data.head} outro={data.outro} size={200} glow="#c6f432" keep>
    <Blur name="fadeFocus" radius={10*end}>
    <Group originX={960} originY={510} scale={(1+.04*ease(tween(f,112,770)))*(1-.06*end)}>
      {[Discover,Species,Quiz].map((Phone,i)=>{
        const k=spring(f-112-8*i,60,{damping:16,stiffness:80,mass:.9})
        return <Group key={i} x={464+i*344} y={196+130*(1-k)} scale={.78} opacity={Math.min(1,k)} rotation={3*(1-k)}>
          <Label y={-24} size={16} fill="#a0a2aa">{['Открытия','Вид','Задание дня'][i]}</Label>
          <Crop name={'phone'+i} width={390} height={844} radius={36}>
            <Phone f={f}/>
          </Crop>
        </Group>
      })}
      <Panels f={f}/>
      <Pointers f={f}/>
    </Group>
    </Blur>
  </Film>
}
