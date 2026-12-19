import {Group,Picture,Crop,spring} from 'wunjo'
import {Film,Label,Button,Cursor,Selection,rise,mix} from 'wunjo/ui'
import data from './data.json'
const dev='#0ea5e9', anna='#e8642c', max='#d946ef'
const props=[
  ['width: 472px;','w-[472px]',740,270],
  ['height: 64px;','h-16',1320,360],
  ['padding: 0 24px;','px-6',640,600],
  ['border-radius: '+data.radius+'px;','rounded-['+data.radius+'px]',1320,670],
  ['background: '+data.color+';','bg-['+data.color+']',965,600],
  ['color: #ffffff;','text-white',1090,270],
  ['font: 700 22px Inter;','font-bold text-[22px]',720,690]
]
const html=[
  ['<article class="card">',0,0,520,740],['  <img src="lake.jpg" alt="">',0,0,520,292],
  ['  <span class="tag">3 дня</span>',24,315,95,40],['  <h3>'+data.title+'</h3>',24,360,450,52],
  ['  <p>'+data.desc+'</p>',24,420,466,38],['  <strong>'+data.price+'</strong>',24,548,260,60],
  ['  <button class="book-button">',24,646,472,64],['    '+data.button,24,646,472,64],
  ['  </button>',24,646,472,64],['</article>',0,0,520,740]
]
function Card(){
  return <Crop id="card" name="cardCrop" x={150} y={140} width={520} height={740} radius={24}>
    <rect width={520} height={740} fill="white"/>
    <Picture src="media/lake.json" width={520} height={292}/>
    <Button x={24} y={318} w={92} h={34} size={18} fill="#d8f7e8" color="#076039">3 дня</Button>
    <Label x={24} y={386} weight={700} size={39} limit={470}>{data.title}</Label>
    <Label x={24} y={440} size={23} fill="#6b7280" limit={470}>{data.desc}</Label>
    <Label x={24} y={576} weight={700} size={43} limit={230}>{data.price}</Label>
    <Label x={255} y={584} fill="#6b7280">/ чел.</Label>
    <rect x={24} y={646} width={472} height={64} rx={data.radius} fill="#eee"/>
  </Crop>
}
function Note({f,x,y,start,end,text,who,color}){
  const on=spring(f-start+18,60,{stiffness:165,damping:17})
  const str=text.slice(0,Math.floor(tween(f,start,end)*text.length))
  return <Group x={x} y={y} scale={on} opacity={1-rise(f,311,341)}>
    <path d="M0 0l80 -38" stroke={color} strokeWidth="3"/>
    <circle r="15" fill={color} stroke="white" strokeWidth="3"/>
    <Group x={70} y={-84}>
      <rect width={409} height={102} rx={16} fill="white"/>
      <circle cx={33} cy={32} r={17} fill={color}/>
      <Label x={61} y={32} weight={700}>{who}</Label>
      <Label x={19} y={72} size={22} limit={372}>{str+(f<end?'|':'')}</Label>
    </Group>
  </Group>
}
function Code({f}){
  const htmlIndex=Math.min(9,Math.floor((f-690)/9))
  return <Group id="code">
    <Group opacity={1-rise(f,660,684)}>
      <Label x={1350} y={246} opacity={rise(f,470,490)} size={25} fill="#c084fc" weight={700}>{f<611?'.book-button {':'className ='}</Label>
      {props.map(([css,tw,x,y],i)=>{
        const t=rise(f,470+i*6,510+i*6), s=spring(f-392-i*5,60,{damping:12,stiffness:160})
        const change=rise(f,600+i*5,620+i*5)
        return <Group key={i} x={mix(x,1370,t)} y={mix(y+Math.sin(f/30+i)*6,296+46*i,t)-Math.sin(Math.PI*t)*60} scale={s}>
          <rect x={-15} y={-25} rx={11} width={css.length*15+32} height={49} fill="#1d2334" opacity={1-t}/>
          <text fontFamily="monospace" fontSize={25} y={8} opacity={1-change}>
            <tspan fill="#9fb0ff">{css.split(':')[0]+':'}</tspan><tspan fill="#ffab7a">{css.split(':')[1]}</tspan>
          </text>
          <text fontFamily="monospace" fontSize={25} y={8+18*(1-change)} fill="#5ee39a" opacity={change}>{tw}</text>
        </Group>
      })}
      <Label x={1350} y={620} opacity={rise(f,520,553)*(1-rise(f,600,620))} fill="#c084fc">{'}'}</Label>
    </Group>
    {f>=690&&html.map(([line,x,y,w,h],i)=>{
      const t=rise(f,690+i*9,706+i*9)
      return <g key={i} opacity={t}>
        {i===htmlIndex&&f<810&&<Selection x={150+x} y={140+y} w={w} h={h} color={dev}/>}
        <text x={950+line.match(/^ */)[0].length*18} y={278+49*i} fontFamily="monospace" fontSize={27} fill={i===htmlIndex?'#5ee39a':'#dfbbfc'}>
          {line.trim().slice(0,Math.ceil(line.length*t))}
        </text>
      </g>
    })}
  </Group>
}
export default function Scene({frame,fps,width,height}){
  const f=frame*60/fps
  const lift=spring(f-356,60,{damping:15,stiffness:120})*(1-rise(f,660,690))
  const dims=rise(f,386,406)*(1-rise(f,460,480))
  return <Film width={width} height={height} f={f} head={data.head} outro={data.outro} glow={dev}>
    <Card/>
    <Group x={mix(174,760,lift)} y={mix(786,470,lift)-Math.sin(Math.PI*lift)*40} scale={1+.14*lift} originX={236} originY={32}>
      <Button id="button" w={472} h={64} r={data.radius} fill={data.color} stroke={f>356&&f<470?dev:undefined} size={22}>{data.button}</Button>
    </Group>
    <g opacity={dims}>
      <path d="M727 420v20m0 -10h538m0 -10v20M1282 466h20m-10 0v72m-10 0h20" stroke={dev} strokeWidth={2} fill="none"/>
      <Button x={958} y={411} w={70} h={35} r={6} fill={dev}>472</Button>
      <Button x={1265} y={484} w={56} h={35} r={6} fill={dev}>64</Button>
    </g>
    <Code f={f}/>
    <Group id="notes">
      <Note f={f} x={574} y={800} start={168} end={222} who="Анна" color={anna} text={data.note1}/>
      <Note f={f} x={590} y={230} start={256} end={296} who="Макс" color={max} text={data.note2}/>
    </Group>
    <Cursor f={f} name="Анна" color={anna} clicks={[150]} keys={[[120,300,1080],[144,574,800],[262,600,1080]]}/>
    <Cursor f={f} name="Макс" color={max} clicks={[240]} keys={[[200,900,-80],[234,590,230],[336,900,-90]]}/>
    <Cursor f={f} name="Разработчик" color={dev} clicks={[356]} keys={[[320,1100,1080],[350,474,820],[396,1100,552],[540,1060,1080]]}/>
  </Film>
}
