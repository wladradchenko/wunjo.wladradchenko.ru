import {Canvas,Group,Video} from 'wunjo'
import {Label,Button,measure} from 'wunjo/ui'
import Logo from './Logo'
import data from './data.json'

const fade=(t,a,b,d=.25)=>Math.min(tween(t,a,a+d),1-tween(t,b-d,b))
function Pen({t}) {
  const k=fade(t,11.35,18.45,.7), a=fade(t,18.1,23.1)
  const w=measure(data.action,20)+18, total=w+39+measure(data.label,20,400)
  return <>
    <Group id="pen" originX={925} originY={50} scale={1+k*(data.zoom-1)}>
      <Video src="media/pen.json" width={1600} height={900} time={Math.max(0,t-11.36)}/>
    </Group>
    <Group id="cue" x={(1600-total)/2} y={781+(1-a)*8} opacity={a}>
      <rect width={total} height={53} rx={13} fill={data.color}/>
      <Button x={9} y={9} w={w} h={35} r={7} color={data.color} fill={data.mint}>{data.action}</Button>
      <Label x={w+23} y={26} fill="white" size={20}>{data.label}</Label>
    </Group>
  </>
}
const formats=[['JPEG',20.60],['PNG',21.7],['SVG',23.72],['PDF',25.07],['EPS',26.75],['Adobe Illustrator',27.6],['Sketch',28.88]]
function Formats({t}) {
  const sizes=formats.map(([s])=>measure(s,20)+26)
  let x=-(sizes.reduce((s,n)=>s+n,0)+60)/2
  const source=t+16.06
  return <>
    <Video src="media/formats.json" width={1600} height={900} time={t}/>
    <Group id="formats" x={775} y={344} opacity={fade(source,16.02,30.05)}>
      <Label center y={20} weight={700} size={36} fill={data.color}>{data.heading}</Label>
      {formats.map(([label,at],i)=>{
        const left=x
        x+=sizes[i]+10
        return <g key={label} opacity={tween(source,at,at+.23)}>
          <Button x={left} y={67} w={sizes[i]} h={42} r={8} fill="#e0f4e9" stroke="#c5ead4" color={data.color}>{label}</Button>
        </g>
      })}
      <Label center size={15} y={135} fill="#48645a" opacity={tween(source,27,27.24)}>{data.hint}</Label>
    </Group>
  </>
}
export default function Scene({frame,fps,width,height}) {
  const t=frame/fps
  return <Canvas width={width} height={height} designWidth={1600} designHeight={900} background={data.background}>
    {t<4.68?<Group x={800} y={450}>
      {t<1.91&&<Logo time={t} data={data}/>}
      <Label id="title" center weight={700} fill={data.color} size={data.size} opacity={fade(t,1.82,4.68,.28)} letterSpacing="-4">{data.title}</Label>
    </Group>:t<16.68?<Pen t={t+6.68}/>:<Formats t={t-16.68}/>}
  </Canvas>
}
