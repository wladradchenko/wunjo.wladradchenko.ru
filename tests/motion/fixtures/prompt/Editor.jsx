import {Group,Picture,spring} from 'wunjo'
import {Label,Button,Selection,rise,mix} from 'wunjo/ui'
import Print,{BOXES,PRINT_ORDER} from './Print'
import Mark from './Mark'
import data from './data.json'

const left=766.5, top=254, scale=386.5/300
export const box=name=>BOXES[name].map((v,i)=>v*scale+[left,top,0,0][i])
const layers=['Фон',data.first,data.second,'Фото двух друзей',data.tag,'23:00-06:00, '+data.date]
const title='TeePublic 1500 × 1995'

function LayerIcon({index}) {
  return <g transform="translate(11 13)" stroke="#585d65" strokeWidth="1.4" fill="none">
    {index===3 ? <path d="M0 2h14v10H0z M1 11l5-5 3 3 2-2 3 3 M10 5h1"/> :
      index===0||index===5 ? <rect width={12} height={12} rx={2}/> : <path d="M1 4V1h11v3 M6.5 1v12 M4 13h5"/>}
  </g>
}

export default function Editor({f}){
  const active=Math.max(0,PRINT_ORDER.filter(([,at])=>f>=470+at).length-1)
  const [name,at]=PRINT_ORDER[active], prev=box(PRINT_ORDER[Math.max(0,active-1)][0])
  const [x,y,w,h]=box(name).map((v,i)=>mix(prev[i],v,rise(f,470+at,486+at)))
  // The inspector uses pixels in the 1500 × 1995 print, relative to its top left.
  const fields=[w,h,x-left,y-top].map(v=>Math.round(v*5/scale))
  const selected=f>=470&&f<690
  const side=d=>spring(f-424-d,60,{damping:16,stiffness:90})*(1-rise(f,716+d,742+d))
  const pulse=tween(f,644,674), toast=rise(f,668,690)
  return <Group opacity={rise(f,424,467)*(1-rise(f,722,762))} originX={960} originY={510} scale={1.04-.04*ease(tween(f,424,742))}>
    <rect width={1920} height={1020} fill="#101011"/>
    <Picture src="media/tee.json" x={510} y={104} width={900} height={810}/>
    <Group x={left} y={top}>
      <Print f={f}/>
      <rect width={386.5} height={514} stroke="#93a7bc" strokeDasharray="6 5" fill="none"/>
    </Group>
    {selected&&<>
      <Selection x={x} y={y} w={w} h={h}/>
      <Button x={x+w/2-66} y={y+h+11} w={132} h={30} size={15} r={6}>{fields[0]+' × '+fields[1]}</Button>
    </>}
    <g transform={`translate(96 72) scale(${side(0)} 1)`}>
      <rect width={300} height={380} rx={18} fill="white"/>
      <Mark x={18} y={19} size={20}/>
      <Label x={48} y={29} weight={700} size={17}>{title}</Label>
      <Label x={18} y={72} size={14} fill="#808792">СЛОИ</Label>
      {layers.map((s,i)=>f>=470+PRINT_ORDER[i][1]&&<Group key={i} x={18} y={321-46*i}>
        {selected&&i===active&&<rect width={264} height={39} fill="#c5eadb" rx={7}/>}
        <LayerIcon index={i}/>
        <Label x={36} y={20} size={16} limit={220}>{s}</Label>
      </Group>)}
    </g>
    <g transform={`translate(1824 72) scale(${side(7)} 1) translate(-280 0)`}>
      <rect width={280} height={324} rx={18} fill="white"/>
      <Label x={20} y={37} weight={700} size={18}>Дизайн</Label>
      <rect x={160-22*pulse} y={19-22*pulse} width={102+44*pulse} height={36+44*pulse}
        fill="#12aa61" opacity={1-pulse} rx={10+22*pulse}/>
      <Button x={160} y={19} w={102} h={36} r={10} size={16}>Экспорт</Button>
      {fields.map((v,i)=><Group key={i} x={20} y={69+50*i}>
        <Label size={16} y={18} fill="#666">{['W','H','X','Y'][i]}</Label>
        <rect x={28} width={212} height={36} fill="#efefef" rx={8}/>
        <Label x={40} y={18} size={16}>{String(v)}</Label>
      </Group>)}
      {[data.paper,data.pink,'#e8337f','#8fe0ff','white'].map((fill,i)=>
        <rect key={i} x={20+40*i} y={273} width={32} height={32} fill={fill} stroke="#eee" rx={8}/>)}
    </g>
    <Group x={1338} y={894+35*(1-toast)} opacity={toast}>
      <rect width={486} height={54} rx={15} fill="white"/>
      <path d="M23 27l5 5 11-11" stroke="#099c6a" fill="none" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round"/>
      <Label x={54} y={27} size={16} weight={700} limit={173}>{title}</Label>
      <Label x={231} y={27} size={16} limit={240}>экспортирован, PNG 4500 px</Label>
    </Group>
  </Group>
}
