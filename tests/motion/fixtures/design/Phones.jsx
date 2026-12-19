import {Picture,Group,Crop,Blur} from 'wunjo'
import {Label,Button,Selection,rise,smooth,wrap} from 'wunjo/ui'
import data from './data.json'

const grey='#64748b', lime='#c6f432', pale='#f1f4f8', green='#12aa61'
const retype=(f,old,next,a,b,c)=>f<b?old.slice(0,Math.ceil(old.length*(1-tween(f,a,b)))):next.slice(0,Math.floor(next.length*tween(f,b,c)))
export const btnText=f=>retype(f,'В коллекцию',data.button,384,414,470)
function Status({white}){
  return <g fill={white?'white':'#0f172a'}>
    <Label x={26} y={23} weight={700} size={14} fill={white?'white':'#0f172a'}>9:41</Label>
    <path d="M322 27v-5h4v5zM328 27v-8h4v8zM334 27V16h4v11z"/>
    <rect x={346} y={17} width={22} height={10} rx={3}/>
  </g>
}
export function Discover({f}){
  const k=rise(f,292,384,smooth)
  const thumbs=[['lake','Озёра',24+238*k],['pines','Сосняк',143],['snow','Тайга',262-238*k]]
  return <Group id="discover">
    <rect width={390} height={844} fill="white"/>
    <Status/>
    <Label x={24} y={68} size={14} fill={grey}>Дикая природа рядом</Label>
    <Label x={24} y={100} size={34} weight={700}>{data.discover}</Label>
    <rect x={24} y={135} width={342} height={46} rx={13} fill={pale}/>
    <circle cx={48} cy={157} r={7} fill="none" stroke={grey} strokeWidth={2}/>
    <path d="M53 162l6 6" stroke={grey} strokeWidth={2}/>
    <Label x={70} y={158} size={15} fill={grey}>Поиск видов и мест</Label>
    <Label x={24} y={217} size={20} weight={700}>Рекомендуем</Label>
    <Label x={335} y={217} size={15} fill="#4d7c0f">Все</Label>
    <defs>
      <linearGradient id="foxShade" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="40%" stopColor="black" stopOpacity="0"/>
        <stop offset="100%" stopColor="black" stopOpacity=".75"/>
      </linearGradient>
    </defs>
    <Crop name="foxPhoto" x={24} y={240} width={342} height={200} radius={20}>
      <Picture src="media/fox.json" width={342} height={200}/>
      <rect width={342} height={200} fill="url(#foxShade)"/>
      <Button x={14} y={14} w={113} h={22} r={6} size={11} fill="#ff5a5f">МЕСТНЫЙ ВИД</Button>
      <Label x={16} y={154} weight={700} size={24} fill="white">{data.fox}</Label>
      <Label x={16} y={179} size={13} fill="#d0d6dc" fontStyle="italic">Vulpes vulpes</Label>
    </Crop>
    <Label x={24} y={475} size={18} weight={700}>Места обитания</Label>
    <Label x={315} y={475} size={15} fill="#4d7c0f">Карта</Label>
    {[2,1,0].map(i=>{
      const [name,title,x]=thumbs[i], active=!i&&f>=286&&f<424
      const lifted=i!==1 && f>=286 && f<394
      return <Group key={i} x={x} y={lifted?490:500} originX={52} originY={52} scale={lifted?1.06:1}>
        {i===0&&lifted&&<Blur name="dragShadow" radius={8}>
          <rect width={104} height={104} rx={16} y={12} fill="black" opacity=".48"/>
        </Blur>}
        <Crop name={name} width={104} height={104} radius={16}>
          <Picture src={'media/'+name+'.json'} width={104} height={104}/>
        </Crop>
        <Label y={119} size={13} weight={600} opacity={i===0?1:1-rise(f,304,324)+rise(f,358,378)}>{title}</Label>
        {active&&<Selection x={0} y={0} w={104} h={104} color="#8b5cf6" label="Место"/>}
      </Group>
    })}
    <rect x={24} y={665} width="342" height={71} rx="13" fill={pale}/>
    <rect x="38" y="682" width="36" height="36" rx="10" fill="#84cc16" opacity=".16"/>
    <g transform="translate(44 688)" stroke="#4d7c0f" strokeWidth="2.2" fill="none">
      <path d="M12 21s-7-6.2-7-11a7 7 0 1 1 14 0c0 4.8-7 11-7 11z"/>
      <circle cx="12" cy="10" r="2.5"/>
    </g>
    <Label x={86} y={690} weight={700} size={14}>Снежный барс замечен</Label>
    <Label x={86} y={710} size={13} fill={grey}>2 км отсюда, 10 минут назад</Label>
    <path d="M37 802v-11l9-8 9 8v11zM147 793a8 8 0 1 1-16 0 8 8 0 1 1 16 0l6 7M222 793h19m-9-10v20M323 802q8-15 17 0m-4-14a5 5 0 1 1-10 0 5 5 0 1 1 10 0" fill="none" stroke={grey} strokeWidth="2"/>
  </Group>
}
export function Species({f}){
  const pink=rise(f,304,330)
  return <Group id="species">
    <rect width={390} height={844} fill="white"/>
    <Picture src="media/tiger.json" width={390} height={360}/>
    <defs><linearGradient id="snowFade" x2="0" y2="1"><stop offset=".35" stopColor="white" stopOpacity="0"/>
      <stop offset="1" stopColor="white"/></linearGradient></defs>
    <rect width={390} height={360} fill="url(#snowFade)"/>
    <Status white/>
    <Button x={24} y={320} w={125} h={27} size={12} fill="#ff5a5f">ПОД УГРОЗОЙ</Button>
    <Label x={24} y={379} weight={700} size={31} limit={267}>{data.tiger}</Label>
    <Label x={310} y={379} weight={700} size={30} fill="#4d7c0f">9.4</Label>
    <Label x={24} y={413} size={15} fill={grey}>Panthera tigris altaica</Label>
    {['300','60','24','500'].map((n,i)=><Group key={i} x={24+i*87} y={445}>
      <rect width={80} height={77} rx={14} fill={pale}/>
      <Label center x={40} y={27} size={21} weight={700}>{n}</Label>
      <Label center x={40} y={55} size={12} fill={grey}>{['кг','км/ч','лет','в природе'][i]}</Label>
    </Group>)}
    {wrap(data.description,342,16).map((s,i)=><Label key={i} x={24} y={556+23*i} size={16} fill={grey}>{s}</Label>)}
    <Group id="button" x={24} y={760}>
      <rect width={342} height={56} rx={16} fill={lime}/>
      <rect width={342} height={56} rx={16} fill={data.color} opacity={pink}/>
      <Label x={171} center y={28} weight={700} fill={pink>.5?'white':'#19260b'} size={18} limit={320}>{btnText(f)+(f>=374&&f<480?'|':'')}</Label>
      {f>=252&&f<708&&<Selection x={-3} y={-3} w={348} h={62} color={green} label="Кнопка"/>}
    </Group>
  </Group>
}
export function Quiz({f}) {
  const title=retype(f,'Определи вид',data.quiz,312,346,404)
  return <Group id="quiz">
    <rect width={390} height={844} fill="white"/>
    <Status/>
    <Label x={24} y={67} size={14} fill={grey}>Задание дня</Label>
    <Label x={345} y={67} size={13} center fill="#4d7c0f">3 / 10</Label>
    <Label x={24} y={104} weight={700} size={31}>{title+(f>=304&&f<424?'|':'')}</Label>
    {f>=304&&f<444&&<Selection x={22} y={80} w={342} h={47} label="Заголовок" color="#f59e0b"/>}
    <Crop name="eye" x={24} y={143} width={342} height={260} radius={18}>
      <Picture src="media/eye.json" width={342} height={260}/>
      <circle cx={171} cy={130} r={32} fill="#0f172a" opacity=".55"/>
      <Label x={171} center y={130} size={30} fill="white" weight={700}>?</Label>
    </Crop>
    <Label x={24} y={435} size={16} weight={700} limit={342}>{data.question}</Label>
    {['Снежный барс','Дымчатый леопард',data.tiger,'Оцелот'].map((s,i)=>{
      const active=i===(f<486?1:2)
      return <Group key={i} x={24} y={492+i*62}>
        <rect width={342} height={52} rx={14} fill={active?(i===2?'#e3f7ea':'#f3fbd9'):pale}
          stroke={active?(i===2?'#22c55e':'#a3cf1f'):'none'} strokeWidth={1.5}/>
        <Label x={16} y={25} size={16} weight={700}>{s}</Label>
        {active&&<path d="M305 25l5 5 10 -12" stroke={i===2?'#16a34a':'#4d7c0f'} fill="none"
          strokeWidth={3} strokeLinecap="round" strokeLinejoin="round"/>}
        {i===2&&f>=486&&f<566&&<Selection x={-2} y={-2} w={346} h={54} color="#f59e0b" label="Ответ"/>}
      </Group>
    })}
    <Button x={24} y={760} w={342} h={56} r={16} size={17} fill={lime} color="#19260b">Следующий вопрос</Button>
  </Group>
}
