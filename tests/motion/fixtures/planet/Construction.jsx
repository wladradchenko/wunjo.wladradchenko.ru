// Adapted from the Glass Planet construction in the original project.
import {Path} from 'wunjo'
import data from './data.json'
import art from './construction.json'

function advance(t,a,b) {
  const u=tween(t,a,b)
  return u<.5 ? 2*u*u : 1-2*(1-u)**2
}
function Art({name,opacity=1}) {
  return opacity>0 ? <g opacity={opacity} dangerouslySetInnerHTML={{__html:art[name]}}/> : null
}
function Trace({d,progress,color=data.trace}) {
  const length=d.startsWith('M418') ? 1483 : d.startsWith('M92') ? 719 : 1230
  return <Path d={d} length={length} draw={progress} fill="none" stroke={color} strokeWidth={3.1} strokeLinecap="round"/>
}
const waves = [
  'M182 496 C254 429 327 441 410 493 C480 542 545 466 653 472 A236 236 0 0 1 182 496Z',
  'M182 493 C250 504 284 553 360 543 C442 533 514 449 651 520 A236 236 0 0 1 182 493Z',
  'M199 578 C282 642 355 646 438 601 C501 568 581 543 641 570 A236 236 0 0 1 199 578Z',
];
const anchors = [
  [[182,496],[410,493],[653,472]], [[182,493],[360,543],[651,520]], [[199,578],[438,601],[641,570]],
];

export default function Construction({step,t}) {
  const tilt = advance(t, 1.24, 2.62);
  const starCount = Number(art['Starlight:count']);
  const firstMoon = starCount - 13;
  const liquidCount = Number(art['Liquid:count']);
  return <g>
        <defs>
          <g dangerouslySetInnerHTML={{__html: art.defs.replace(/^<defs[^>]*>|<\/defs>$/g, '')}} />
          <linearGradient id="base-fill"><stop stopColor="#ebebeb"/><stop offset="1" stopColor="#74d8e5"/></linearGradient>
        </defs>
        <Art name="Deep-Space" />
        {step === 'orbit' && (
          <g transform={`rotate(${-26 * tilt} 418 493)`}>
            <ellipse cx={418} cy={493} rx={326} ry={236 - 135 * advance(t, .49, 1.32)}
              fill="none" stroke={data.orbit} strokeWidth={2} opacity={advance(t, .07, .51) * (1 - advance(t, 2.74, 3.48))} />
          </g>
        )}
        {step === 'orbit' && <Art name="Back-Orbit" opacity={advance(t, 2.48, 3.45)} />}
        {step !== 'glass' && step !== 'orbit' && <Art name="Back-Orbit" />}
        {step === 'glass' ? (
          <>
            <Art name="Glass-Shell:0" opacity={advance(t, .52, 2.1)} />
            <circle cx={418} cy={493} r={236} fill="url(#base-fill)" />
            <circle cx={418} cy={493} r={236} fill="url(#glass)" opacity={advance(t, .02, 1.35)} />
            <Trace d="M418 257 A236 236 0 1 1 417.99 257Z" progress={advance(t, .36, 2.27)} />
            <Art name="Glass-Shell:1" opacity={advance(t, 2.3, 2.91)} />
            {[2,3,4,5].map((n) => <Art name={`Glass-Shell:${n}`} key={n}
              opacity={advance(t, 1.94 + n * .19, 2.34 + n * .19)} />)}
          </>
        ) : <Art name="Glass-Shell" />}
        {step === 'orbit' && (
          <g transform={`rotate(${-26 * tilt} 418 493)`}>
            <path d={`M92 493 A326 ${236 - 135 * advance(t, .49, 1.32)} 0 0 0 744 493`}
              fill="none" stroke={data.orbit} strokeWidth={2} strokeDasharray="6 8"
              opacity={advance(t, .07, .51) * (1 - advance(t, 2.68, 3.51))} />
          </g>
        )}
        {step === 'waves' && (
          <>
            {waves.map((d,i) => {
              const start = i * 1.07 + .06;
              const drawn = advance(t, start, start + .78);
              const fill = advance(t, start + .68, start + 1.10);
              const guides = drawn * (1 - fill);
              return <g key={d}>
                <Art name={`Liquid:${i}`} opacity={fill} />
                {fill < .99 && <Trace d={d} progress={drawn} />}
                <g opacity={guides}>
                  {anchors[i].map(([x,y]) => <rect key={x} x={x - 3} y={y - 3} width={6} height={6} rx={1}
                    fill="#111e42" stroke="#b7efff" strokeWidth={1.5} />)}
                </g>
              </g>;
            })}
            {Array.from({length: liquidCount - 3}, (_,i) => <Art name={`Liquid:${i+3}`}
              key={i} opacity={advance(t, 2.97 + i*.1, 3.37 + i*.1)} />)}
          </>
        )}
        {(step === 'light' || step === 'details') && <Art name="Liquid" />}
        {step === 'light' && (
          <g transform="rotate(-26 418 493)">
            <Trace d="M92 493 A326 101 0 0 0 744 493" progress={advance(t,.16, 2.44)} color="#ffead1"/>
          </g>
        )}
        {step === 'light' && <Art name="Front-Orbit" opacity={advance(t,2.37,3.15)} />}
        {step === 'details' && (
          <>
            <Art name="Front-Orbit" />
            <Art name={`Starlight:${firstMoon}`} opacity={advance(t,.05,.83)} />
            <Art name={`Starlight:${firstMoon+1}`} opacity={advance(t,.38,1.03)} />
            {t > .90 && t < 1.76 && (() => {
              const p = advance(t,.90,1.72);
              return <circle cx={182 + (668-182)*p} cy={296 + (700-296)*p} r={35-19*p}
                fill="url(#moon)" stroke="#ffded0" strokeWidth={1.6} opacity={1-advance(t,1.68,1.76)} />;
            })()}
            {[2,3].map(n => <Art key={n} name={`Starlight:${firstMoon+n}`} opacity={advance(t,1.67,1.93)} />)}
            {Array.from({length:starCount}, (_,i) => i).filter(i => i < firstMoon || i >= firstMoon+4).map((i) => (
              <Art key={i} name={`Starlight:${i}`} opacity={advance(t, 1.9 + (i%13)*.078, 2.45 + (i%13)*.078)} />
            ))}
          </>
        )}
  </g>
}
