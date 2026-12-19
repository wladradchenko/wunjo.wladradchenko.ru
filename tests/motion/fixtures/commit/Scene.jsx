import {Group,Picture,Crop,spring} from 'wunjo'
import {Film,Label,Button,Cursor,rise,mix,track,Selection} from 'wunjo/ui'
import data from './data.json'

const versions=[[0,0,0],[1,0,0],[1,1,0],[1,1,1],[0,0,0]]
const names=['Влад','Влад','Анна','Макс','Влад']
const colors=['#475dd3','#475dd3','#e8642c','#d946ef','#475dd3']
const saves=[0,0,300,476,740]
function Poster({state:[photo,moved,color],name,outline,stroke=0}) {
  const btn=mix(400+250*photo,400,moved)
  return <>
    <rect width={640} height={760} fill="#fff7ef" rx={10} stroke={outline} strokeWidth={stroke}/>
    {[data.line1,data.line2].map((line,i)=><g key={i}>
      {['#1f2328',data.color].map((fill,j)=><Label key={j} x={48} y={118+125*i} size={132}
        weight={700} letterSpacing="-6" limit={560} fill={fill} opacity={j?color:1}>{line}</Label>)}
    </g>)}
    <Label x={52} y={350} size={30} fill="#747884">{data.subtitle}</Label>
    {photo>0&&<Group originX={320} originY={510} scale={.9+.1*photo} opacity={photo}>
      <Crop name={name} x={48} y={400+moved*100} width={544} height={220} radius={18}>
        <Picture src="media/lake.json" width={544} height={220}/>
      </Crop>
    </Group>}
    <Button x={48} y={btn} w={260} h={72} fill="#1f2328" size={26}>{data.button}</Button>
  </>
}
export default function Scene({frame,fps,width,height}) {
  const f=frame*60/fps
  const arrival=saves.map((t,i)=>i<2?1:rise(f,t+20,t+50))
  const n=arrival.reduce((a,b)=>a+b,0)
  const slot=i=>960+(i-(n-1)/2)*data.gap
  const [p]=track(f,[[560,3],[600,2],[630,2],[660,1],[700,0]],ease)
  const state=f<560?[1,rise(f,190,250),rise(f,404,432)]:versions[Math.floor(p)].map((v,i)=>mix(v,versions[Math.ceil(p)][i],p%1))
  const head=f>=760?4:f>=560?p:f>=476?3:f>=300?2:1
  const flash=Math.max(...saves.slice(2).map(t=>rise(f,t-4,t)*(1-rise(f,t,t+18))))
  return <Film width={width} height={height} f={f} head={data.head} outro={data.outro}>
    <Group id="poster" x={720} y={70} scale={.75*(.92+.08*spring(f-96,60,{damping:16,stiffness:110}))}>
      <Poster state={state} name="main" outline="#12aa61" stroke={flash*16}/>
      {f>182&&f<290&&<Selection x={44} y={646-state[1]*250} w={268} h={80} color={colors[2]}/>}
      {f>392&&f<466&&<Selection x={40} y={52} w={460} h={264} color={colors[3]}/>}
    </Group>
    <Group id="history">
      <path d="M210 670H1710" stroke="#303036" strokeWidth={2}/>
      {versions.map((s,i)=>{
        const on=Math.max(0,1-Math.abs(head-i)), t=saves[i]
        if(!arrival[i]) return null
        return <Group key={i} x={slot(i)} y={700}>
          {arrival[i]===1&&<Group scale={.2+.024*on}><Group x={-320}>
            <Poster state={s} name={'thumb'+i} outline={colors[i]} stroke={32*on}/>
          </Group></Group>}
          <g opacity={rise(f,i<2?106:t+40,i<2?126:t+60)*(.55+.45*on)}>
            <Label center y={197} weight={700} fill={colors[i]}>{names[i]}</Label>
            <Label center y={227} size={19} fill="#d4d6db" limit={250}>{data.versions[i]}</Label>
          </g>
        </Group>
      })}
    </Group>
    {saves.map((t,i)=>{
      if(!t||f<t||f>=t+50)return null
      const k=rise(f,t,t+44), arc=Math.sin(Math.PI*k)
      return <Group key={i} x={mix(720,slot(i)-64,k)} y={70+630*k-120*arc} scale={.75-.55*k} rotation={-6*arc}>
        <Poster state={versions[i]} name="fly"/>
      </Group>
    })}
    {[290,466].map(t=><Group key={t} opacity={rise(f,t-14,t-5)*(1-rise(f,t+8,t+14))}>
      <Button x={881} y={325} w={158} h={60} fill="#1f2328" size={26}>Ctrl + S</Button>
    </Group>)}
    <Cursor f={f} name="Анна" color={colors[2]} clicks={[182]} keys={[[130,500,1080],[180,856,595],[190,856,595],[250,856,407],[310,420,1080]]}/>
    <Cursor f={f} name="Макс" color={colors[3]} clicks={[392]} keys={[[330,1500,1080],[386,960,220],[452,980,240],[502,1500,1080]]}/>
    <Cursor f={f} name="Влад" color={colors[0]} clicks={[724]} keys={[[620,300,1080],[718,slot(0)+20,770],[764,slot(0)+40,810],[860,slot(0)+40,810]]}/>
  </Film>
}
