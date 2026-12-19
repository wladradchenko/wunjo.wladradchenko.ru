// Adapted from Wunjo Design's Draw film. Fox illustration credited in fox.json.
import {Group, Path, spring} from 'wunjo'
import {rise} from './timing'
import landscape from './landscape.json'
import data from './data.json'
import fox from './fox.json'

const {shapes:SHAPES, clouds:CLOUDS, pineLengths, inkLength} = landscape
const LAYERS = fox.paths
const INK_LAYER = LAYERS[LAYERS.length - 1]
const GRAIN = Array.from({length: 320}, (_,i) =>
  `M${i*197%59} ${i*i*47%53}h1`).join('')

const rnd = (seed) => { const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };

const BOX = {x: 78.92, y: 245.18, w: 212.14, h: 238.61};
const S = 3.3;
const FX = data.foxX, FY = data.foxY;   // top-left of the fox on screen
const foxT = `translate(${FX} ${FY}) scale(${S}) translate(${-BOX.x} ${-BOX.y})`;
const FOX_C = {x: BOX.x + BOX.w * 0.5, y: BOX.y + BOX.h * 0.55};

const pine = (x, base, h) => {
  const w = h * 0.46;
  return `M${x} ${base - h} L${x + w * 0.22} ${base - h * 0.66} L${x + w * 0.12} ${base - h * 0.66} L${x + w * 0.38} ${base - h * 0.33} L${x + w * 0.2} ${base - h * 0.33} L${x + w * 0.5} ${base} L${x - w * 0.5} ${base} L${x - w * 0.2} ${base - h * 0.33} L${x - w * 0.38} ${base - h * 0.33} L${x - w * 0.12} ${base - h * 0.66} L${x - w * 0.22} ${base - h * 0.66} Z`;
};
const PINES = Array.from({length: 38}, (_, i) => {
  const x = -20 + i * 53 + rnd(i) * 30;
  const base = 650 - Math.sin(x / 1920 * Math.PI) * 10 + rnd(i + 50) * 14;
  return pine(x, base, 70 + rnd(i + 9) * 110);
});

const cubic = (p0, p1, p2, p3, n = 24) =>
  Array.from({length: n + 1}, (_, i) => {
    const t = i / n, u = 1 - t;
    return [u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
            u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1]];
  });
const brushPath = (pts, upto, base) => {
  const n = Math.max(2, Math.floor(pts.length * upto));
  const L = [], R = [];
  for (let i = 0; i < n; i++) {
    const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)];
    let dx = b[0] - a[0], dy = b[1] - a[1]; const len = Math.hypot(dx, dy) || 1; dx /= len; dy /= len;
    const w = base * (0.04 + 0.96 * Math.pow(1 - i / (pts.length - 1), 0.9)) / 2;   // heavy at the root, light at the tip
    L.push([pts[i][0] - dy * w, pts[i][1] + dx * w]); R.push([pts[i][0] + dy * w, pts[i][1] - dx * w]);
  }
  return {d: 'M' + L.map((p) => p.join(' ')).join(' L') + ' L' + R.reverse().map((p) => p.join(' ')).join(' L') + ' Z', tip: pts[n - 1]};
};
const GREENS = ['#24502a', '#3a7034', '#5d9a45', '#2f6230'];
const BLADES = Array.from({length: 70}, (_, i) => {
  const left = i < 46;
  const x = left ? i * 19 + rnd(i) * 14 - 10 : 1060 + (i - 46) * 36 + rnd(i) * 20;
  const h = (left ? 90 : 60) + rnd(i + 3) * (left ? 150 : 70);
  const bend = (rnd(i + 7) - 0.35) * h * 0.7;
  const y0 = 1035;
  return {pts: cubic([x, y0], [x + bend * 0.1, y0 - h * 0.45], [x + bend * 0.55, y0 - h * 0.85], [x + bend, y0 - h]), w: 12 + rnd(i + 11) * 10, color: GREENS[i % 4], at: 560 + i * 1.3};
});
const FLOWERS = Array.from({length: 22}, (_, i) => ({x: 60 + rnd(i + 70) * 900, y: 800 + rnd(i + 90) * 170, r: 6 + rnd(i + 30) * 5, c: ['#ffd166', '#ff8fa3', '#ffffff'][i % 3], at: 610 + i * 2}));
const FLIES = Array.from({length: 26}, (_, i) => ({x: rnd(i + 200) * 1920, y: 520 + rnd(i + 300) * 420, ph: rnd(i + 400) * 6.28, at: 690 + i * 2}));
const RAYS = Array.from({length: 12}, (_, i) => i * 30);
const SUN = {x: 640, y: 380, r: 120};

const SUN_ANCHORS = [[1, 0], [0, 1], [-1, 0], [0, -1]].map(([dx, dy], i) => ({x: SUN.x + dx * SUN.r, y: SUN.y + dy * SUN.r, k: i / 4}));

function Anchors({list,k,opacity}) {
  if (!k || !opacity) return null
  return <g opacity={opacity}>{list.map(({x,y,k:at},i) => k >= at-.001 &&
    <rect key={i} x={x-7} y={y-7} width="14" height="14" fill="#fff" stroke={data.ink} strokeWidth="2"/>)}</g>
}

export default function Landscape({f}) {
  const anchors = true
  const cam = tween(f,0,960,1,1.07)
  const r = (frame,start,end,from=0,to=1,curve=rise) => from+(to-from)*curve(tween(frame,start,end))
  const sketch = (a,b) => r(f,a,b,0,1,t => t<.5 ? 2*t*t : 1-2*(1-t)**2)
  const fillR = at => 2300*tween(f,at,at+55)**2
  const lineFade = at => 1-r(f,at+30,at+80)
  const ink = sketch(120,340)
  const quadraticOut = t => 1-(1-t)**2
  const foxFill = LAYERS.slice(0,-1).map((_,i) => quadraticOut(tween(f,470+i*7,510+i*7)))
  const glow = r(f,660,720)
  const noise = r(f,710,750)
  return <>
  <defs>
    <pattern id="grain" patternUnits="userSpaceOnUse" width="59" height="53">
      <path stroke="#000" strokeWidth="1.3" d={GRAIN}/>
    </pattern>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stopColor={data.sky} /><stop offset="0.38" stopColor="#9c6a9c" /><stop offset="0.62" stopColor="#f39a6b" /><stop offset="0.8" stopColor="#ffd49a" />
    </linearGradient>
    <linearGradient id="mount" x1="0" y1="0.3" x2="0" y2="0.7"><stop offset="0" stopColor="#7c6aa8" /><stop offset="1" stopColor="#c58aa0" /></linearGradient>
    <linearGradient id="meadow" x1="0" y1="0.7" x2="0" y2="1"><stop offset="0" stopColor="#86b05a" /><stop offset="1" stopColor="#4f8040" /></linearGradient>
    <linearGradient id="hill" x1="0" y1="0.85" x2="0" y2="1"><stop offset="0" stopColor="#4b7a3c" /><stop offset="1" stopColor="#2c5228" /></linearGradient>
    <radialGradient id="sunGlow"><stop offset="0" stopColor="#fff4cf" stopOpacity="0.95" /><stop offset="0.35" stopColor="#ffd59a" stopOpacity="0.45" /><stop offset="1" stopColor="#ffb070" stopOpacity="0" /></radialGradient>
    <radialGradient id="fly"><stop offset="0" stopColor="#fffbd0" /><stop offset="0.3" stopColor="#ffe873" stopOpacity="0.8" /><stop offset="1" stopColor="#ffd84a" stopOpacity="0" /></radialGradient>
    <radialGradient id="vig" cx="0.5" cy="0.5" r="0.75"><stop offset="0.62" stopColor="#000" stopOpacity="0" /><stop offset="1" stopColor="#1b0f1e" stopOpacity="0.38" /></radialGradient>
    {SHAPES.map((s, i) => <clipPath key={i} id={`c${i}`}><circle cx={s.seed[0]} cy={s.seed[1]} r={fillR(s.paint)} /></clipPath>)}
    <clipPath id="cSky"><circle cx={SUN.x} cy={SUN.y} r={fillR(300)} /></clipPath>
    <clipPath id="cCloud"><circle cx={900} cy={180} r={fillR(460)} /></clipPath>
    <clipPath id="cFox"><circle cx={FOX_C.x} cy={FOX_C.y} r={r(f, 470, 600, 0, 260)} /></clipPath>
    {ink > 0 && ink < 1 && <mask id="inkReveal" maskUnits="userSpaceOnUse" x="76" y="240" width="222" height="252">
      <path d={INK_LAYER.d} fill="none" stroke="#fff" strokeWidth={6} strokeLinecap="round" strokeDasharray={inkLength} strokeDashoffset={(1 - ink) * inkLength} />
    </mask>}
  </defs>

  <g transform={`translate(1360 560) scale(${cam}) translate(-1360 -560)`}>
    <rect x="-100" y="-100" width="2120" height="1220" fill={data.paper} />

    {/* sky and sun pour in from the sun */}
    <g data-element="sky" clipPath="url(#cSky)"><rect x="-100" y="-100" width="2120" height="1220" fill="url(#sky)" /></g>
    <circle cx={SUN.x} cy={SUN.y} r={SUN.r} data-element="sun" fill={data.sun} clipPath="url(#cSky)" />
    {glow > 0 && (
      <g opacity={glow}>
        <g transform={`rotate(${f * 0.06} ${SUN.x} ${SUN.y})`}>
          {RAYS.map((a) => <path key={a} d={`M${SUN.x} ${SUN.y} L${SUN.x + 1500} ${SUN.y - 70} L${SUN.x + 1500} ${SUN.y + 70} Z`} transform={`rotate(${a} ${SUN.x} ${SUN.y})`} fill="#fff1c9" opacity="0.08" />)}
        </g>
        <circle cx={SUN.x} cy={SUN.y} r={460} fill="url(#sunGlow)" />
      </g>
    )}
    <circle cx={SUN.x} cy={SUN.y} r={SUN.r} fill="none" stroke={data.ink} strokeWidth="3" strokeDasharray={2*Math.PI*SUN.r} strokeDashoffset={(1 - sketch(20,80))*2*Math.PI*SUN.r} opacity={lineFade(300)} />
    {anchors && <Anchors list={SUN_ANCHORS} k={sketch(20, 80)} opacity={lineFade(300)} />}

    {/* clouds */}
    {CLOUDS.map((c, i) => (
      <g key={i}>
        <path d={c.d} fill="#ffd9c8" opacity="0.92" clipPath="url(#cCloud)" />
        <Path d={c.d} fill="none" stroke={data.ink} strokeWidth="3" strokeLinejoin="round" length={c.length} draw={sketch(c.at, c.at + 60)} opacity={lineFade(460)} />
        {anchors && <Anchors list={c.anchors} k={sketch(c.at, c.at + 60)} opacity={lineFade(460)} />}
      </g>
    ))}

    {/* mountains, forest, meadow, hill */}
    {SHAPES.map((s, i) => (
      <g key={i}>
        <path d={s.top + s.close} fill={s.fill} clipPath={`url(#c${i})`} />
        {i === 1 && <g clipPath={`url(#c${i})`} fill="#3d4a78">{PINES.map((d, k) => <path key={k} d={d} />)}</g>}
        {i === 1 && <g fill="none" stroke={data.ink} strokeWidth="2.5" strokeLinejoin="round" opacity={lineFade(s.paint)}>
          {PINES.map((d, k) => <Path key={k} d={d} length={pineLengths[k]} draw={sketch(70 + k * 2.4, 110 + k * 2.4)} />)}
        </g>}
        <Path d={s.top} fill="none" stroke={data.ink} strokeWidth="3" strokeLinecap="round" length={s.length} draw={sketch(s.sketch[0], s.sketch[1])} opacity={lineFade(s.paint)} />
        {anchors && <Anchors list={s.anchors} k={sketch(s.sketch[0], s.sketch[1])} opacity={lineFade(s.paint)} />}
      </g>
    ))}

    {/* flowers pop on the meadow */}
    {FLOWERS.map((fl, i) => {
      const s = spring(f - fl.at, 60, {damping: 10, stiffness: 200});
      return s > 0.01 && <circle key={i} cx={fl.x} cy={fl.y} r={fl.r * s} fill={fl.c} />;
    })}

    {/* the fox: lines by pen, then colour flows in under them */}
    <Group id="fox" transform={foxT}>
      <ellipse cx={FOX_C.x + 8} cy={BOX.y + BOX.h - 2} rx={BOX.w * 0.42} ry={7} fill="#1d3a1a" opacity={0.35 * r(f, 560, 620)} />
      <g clipPath="url(#cFox)">
        {/* the traced layers leave the eye whites empty: cream under the eyes, seams closed by a stroke in each layer's own colour */}
        {foxFill[0] > 0 && <g fill="#fcf0d9" opacity={foxFill[0]}><ellipse cx={197} cy={315} rx={14} ry={11} /><ellipse cx={236} cy={313} rx={11} ry={11} /><ellipse cx={235} cy={331} rx={11} ry={8} /></g>}
        {LAYERS.slice(0, -1).map((l, i) => foxFill[i] > 0 && <path key={i} d={l.d} fill={l.fill} stroke={l.fill} strokeWidth={0.8} opacity={foxFill[i]} />)}
      </g>
      {ink > 0 && <path d={INK_LAYER.d} fill={INK_LAYER.fill} mask={ink < 1 ? 'url(#inkReveal)' : undefined} />}
    </Group>

    {/* grass in front, stroke by stroke */}
    {BLADES.map((b, i) => {
      const k = r(f, b.at, b.at + 20, 0, 1, quadraticOut);
      if (k <= 0) return null;
      const p = brushPath(b.pts, k, b.w);
      return <path key={i} d={p.d} fill={b.color} />;
    })}

    {/* fireflies */}
    {FLIES.map((fl, i) => {
      const k = r(f, fl.at, fl.at + 30);
      if (k <= 0) return null;
      const x = fl.x + Math.sin(f / 40 + fl.ph) * 30, y = fl.y + Math.cos(f / 55 + fl.ph) * 20 - (f - fl.at) * 0.15;
      const tw = 0.6 + 0.4 * Math.sin(f / 8 + fl.ph * 3);
      return <circle key={i} cx={x} cy={y} r={26} fill="url(#fly)" opacity={k * tw} />;
    })}
  </g>

  <rect x="0" y="0" width="1920" height="1020" fill="url(#vig)" opacity={r(f, 400, 500)} />
  {noise > 0 && <rect x="0" y="0" width="1920" height="1020" fill="url(#grain)" opacity={0.16 * noise} />}

  </>
}
