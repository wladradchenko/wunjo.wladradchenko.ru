import {Group,Picture,Crop,spring} from 'wunjo'
import {Film,Label,Button,rise,mix,measure,track,wrap} from 'wunjo/ui'
import data from './data.json'

function Site({w,h,t,badges,name}) {
  const mobile=w<data.phone, stacked=w<908
  const margin=mobile?22:44, col=stacked?w-2*margin:(w-2*margin+20)/2
  const photoW=stacked?col:w-col-2*margin-40
  const k=(from,n=22)=>t===null?1:rise(t,from,from+n)
  const size=Math.min(92,Math.max(44,w*.068))
  const lines=wrap(data.headline,col,size,700), sub=wrap(data.description,Math.min(col,520),mobile?22:25)
  const subY=lines.length*size+20, btnY=subY+sub.length*30+25
  const top=stacked?94:110+(450-btnY-56)/2
  const photoY=stacked?top+btnY+84:110
  const ph=stacked?Math.min(mobile?300:450,h-photoY-12):460
  const badge=(x,y,str)=><Group x={x} y={y} scale={badges}>
    <Button w={119} h={27} r={7} size={16} fill="#7c3aed">{str}</Button>
  </Group>
  let wordIndex=0
  return <>
    <rect width={w} height={h} fill={data.background}/>
    <circle cx={margin+8} cy={38} r={8} fill={data.accent}/>
    <Label x={margin+24} y={38} weight={700} size={28}>{data.brand}</Label>
    {mobile?<path d={`M${w-50} 29h25m-25 9h25m-25 9h25`} stroke="#222" strokeWidth={3}/>:<>
      {['Туры','Снаряжение','Истории'].map((s,i)=><Label key={i} x={w-[483,403,257][i]} y={38} size={19} fill="#676e78">{s}</Label>)}
      <Button x={w-153} y={16} w={111} h={44} fill="#1f2328" size={18}>Купить</Button>
    </>}
    <Group x={margin} y={top}>
      {badges>0&&badge(0,-40,'Всплытие')}
      {lines.map((line,i)=>{
        let x=0
        return line.split(' ').map(word=>{
          const index=wordIndex++, fade=k(index*5), left=x
          x+=measure(word,size)+size*.21
          return <Label key={index} x={left} y={(i+.46)*size+40*(1-fade)} size={size} opacity={fade}
            letterSpacing={-.04*size} weight={700} fill={index>=2?data.accent:'#1f2328'}>{word}</Label>
        })
      })}
      {sub.map((s,i)=><Label key={i} y={subY+13+i*30} opacity={k(30)} size={mobile?22:25} fill="#6b7280">{s}</Label>)}
      {[data.primary,data.secondary].map((s,i)=>{
        const bw=i?Math.min(150,col*.35):Math.min(220,col*.61)
        const pop=t===null?1:spring(t-40-i*6,60,{damping:10,stiffness:180})
        return <Group key={i} x={i?Math.min(220,col*.61)+10:0} y={btnY} scale={pop} originX={bw/2} originY={28}>
          <Button w={bw} h={56} size={20} color={i?'#1f2328':'white'} stroke={i?'#1f2328':undefined}
            fill={i?'none':data.accent}>{s}</Button>
        </Group>
      })}
      {badges>0&&badge(396,15+btnY,'Появление')}
    </Group>
    {badges>0&&badge(w-margin-photoW,photoY-40,'Парение')}
    {ph>0&&<Group x={w-margin-photoW} y={photoY+Math.sin(t/22)*10} scale={.94+.06*k(10,30)}
      originX={photoW/2} originY={ph/2} opacity={k(10,30)}>
      <Crop name={'photo'+name} width={photoW} height={ph} radius={26}>
        <Picture src="media/lake.json" width={photoW} height={ph}/>
      </Crop>
    </Group>}
  </>
}
function Browser({w,h,t,name,chrome=1,url=data.site,badges=0,pulse=0}){
  return <Crop name={'window'+name} width={w} height={h} radius={16}>
    <Group id={name==='main'?'url':undefined} opacity={chrome}>
      <rect width={w} height={52} fill="#eceef1"/>
      {['#ff5f57','#febc2e','#28c840'].map((c,i)=><circle key={i} cx={25+i*23} cy={26} r={7} fill={c}/>)}
      <Button x={w/2-96} y={9} w={192} h={34} fill="white" color="#6b7280" r={8} size={17}>{url}</Button>
      {pulse>0&&<Group originX={w/2} originY={26} scale={1+pulse*2} opacity={1-pulse}>
        <rect x={w/2-115} y={6} width={230} height={40} rx={19} stroke={data.accent} strokeWidth={3} fill="none"/>
      </Group>}
    </Group>
    <Group y={52*chrome}><Site name={name} w={w} h={h-52*chrome} t={t} badges={badges}/></Group>
  </Crop>
}
const devices=[[1440,900,.56,170,'Компьютер'],[768,1024,.5,1046,'Планшет'],[390,844,.62,1506,'Телефон']]
export default function Scene({width,height,fps,frame}){
  const f=frame*60/fps, [w]=track(f,[[450,1400],[510,960],[570,960],[640,440]],ease)
  const dev=rise(f,676,706), a=f<176?null:f<370?f-176:f-370
  const badges=spring(f-150,60,{damping:12,stiffness:180})*(1-rise(f,310,330))
  return <Film width={width} height={height} f={f} head={data.head} outro={data.outro} end={850} glow="#7c3aed">
    {dev<1&&<Group id="site" x={960-w/2} y={110+80*(1-rise(f,96,130))} opacity={1-dev}>
      <Browser w={w} h={800} t={a} name="main" badges={badges} chrome={rise(f,330,360)}
        url={data.site.slice(0,Math.floor(data.site.length*tween(f,350,386)))} pulse={rise(f,390,440)}/>
      {f>430&&<Button x={w/2-68} y={840} w={136} h={45} fill="#39393b">{Math.round(390+(w-440)*1050/960)+' px'}</Button>}
    </Group>}
    {dev>0&&<Group id="devices" opacity={dev}>
      {devices.map(([dw,dh,s,x,title],i)=>{
        const t=f-676-i*8, on=Math.min(1,spring(t,60,{damping:15,stiffness:120}))
        return <Group key={i} x={x} y={860-(dh+52)*s+60*(1-on)} opacity={on}>
          <Group scale={s}><Browser name={i} w={dw} h={dh+52} t={t-10}/></Group>
          <Label x={dw*s/2} center y={(dh+52)*s+31} fill="#c9ccd1">{title+' '+dw}</Label>
        </Group>
      })}
    </Group>}
  </Film>
}
