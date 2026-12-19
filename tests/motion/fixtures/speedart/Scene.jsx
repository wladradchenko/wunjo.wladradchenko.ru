import {Canvas,Video,Crop,Group} from 'wunjo'
import recording from './speedart-live.json'
import data from './data.json'

const {events,board:[x,y,w,h],cleanCrop:[cx,cy,cw,ch]}=recording
const toolbar=[870,0,366,321], fill=[1132,589,430,489]
const shots=[
  ['sphere',101,50,[[toolbar,.10,.88],[fill,2.58,5.92]]],
  ['waves',108,74,[[toolbar,.11,.82],[fill,6.04,8.68]]],
  ['second_wave',91,74,[[fill,4.79,7.5]]],
  ['third_wave',98,74,[[fill,4.73,7.45]]],
  ['clip',61,12],['orbit',86,50],
  ['moons',101,12,[[fill,1.24,4.69],[fill,6.14,7.51]]],
  ['lights',115,12],['lettering',88,50],['finished',91,12]
]
const palettes=[[8.96,12.32],[19.24,22],[27.12,29.8],[34.84,37.64],[44.4,47.76],[49.28,50.24]]
const smooth=(t,a,b)=>ease(tween(t,a,b))

function Screen({time,view,left,top,width,opacity=1}){
  return <Crop id="tool" name="toolCrop" x={left} y={top} width={width} view={view} radius={data.radius} opacity={opacity}>
    <Video src="media/live.json" time={time} width={1800} height={1080} fit="stretch"/>
  </Crop>
}
function Board({time,view}) {
  const height=view[3]*1080/view[2]
  return <Group id="canvas" y={(1920-height)/2}>
    <defs>
      <linearGradient id="edge" x2="0" y2="1">
        {[0,.05,.95,1].map((n,i)=><stop key={i} offset={n} stopColor="white" stopOpacity={i===0||i===3?0:1}/>)}
      </linearGradient>
      <mask id="soft"><rect width="1080" height={height} fill="url(#edge)"/></mask>
    </defs>
    <g mask="url(#soft)">
      <Crop name="mainCrop" view={view} width={1080}>
        <Video src="media/clean.json" time={time} x={cx} y={cy} width={cw} height={ch} fit="stretch"/>
      </Crop>
    </g>
  </Group>
}
function Live({f}){
  let i=0
  while(i<shots.length-1 && f>=shots[i][1]) f-=shots[i++][1]
  const [key,frames,margin,focus=[]]=shots[i]
  const start=events[key], end=shots[i+1]?events[shots[i+1][0]]:start+1.04
  const seen=(end-start)*f/frames, time=start+seen
  const view=[x+margin,y+26,w-2*margin,h-60]
  const palette=palettes.find(([a,b])=>time>=a-.4&&time<=b+.36)
  if(palette) {
    const [a,b]=palette
    view[2]-=Math.max(0,view[0]+view[2]-1144)*(smooth(time,a-.4,a-.04)-smooth(time,b+.03,b+.36))
  }
  if(key==='finished') {
    const push=smooth(f,0,frames)*data.zoom
    view[0]+=view[2]*push; view[1]+=view[3]*push
    view[2]*=1-2*push; view[3]*=1-2*push
  }
  const [target,a,b]=focus.find(([,a,b])=>seen>=a&&seen<b+.47)||[]
  const zoom=target?smooth(seen,a,a+.46)-smooth(seen,b,b+.47):0
  return <g opacity={i===0?smooth(f,0,8):1}>
    <Board view={view} time={time}/>
    {zoom>.04&&<Screen time={time} view={target} opacity={zoom}
      left={target===fill?522+(1-zoom)*141:202}
      top={target===fill?891+(1-zoom)*106:234-(1-zoom)*75}
      width={target===fill?data.insetWidth-31*(1-zoom):634+zoom*85}/>}
    {key==='clip'&&seen>=1.2&&seen<=1.95&&<Screen time={time} view={[881,1015,211,63]} top={1452} left={84} width={435}/>}
    {key==='orbit'&&time>events.tilt+.03&&time<events.tilt+1.1&&<Screen time={time} view={[1427,225,304,184]} top={1370} left={84} width={474}/>}
  </g>
}
export default function Scene({frame,fps,width,height}) {
  const f=25*frame/fps
  return <Canvas width={width} height={height} designWidth={1080} designHeight={1920} background={data.background}>
    {f<31&&<g opacity={1-smooth(f,22,31)}>
      <Board time={events.finished+.24} view={[x+48,y+41,w-96,h-90]}/>
    </g>}
    {f>=30&&f<73&&<Video src="media/hook.json" time={(f-30)/25} width={1080} height={1920}
      opacity={smooth(f,30,39)*(1-smooth(f,63,73))}/>}
    {f>=65&&<Live f={f-65}/>}
  </Canvas>
}
