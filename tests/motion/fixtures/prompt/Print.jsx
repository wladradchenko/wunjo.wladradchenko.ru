import {Picture,Group,spring} from 'wunjo'
import {rise as r} from 'wunjo/ui'
import data from './data.json'
const PINK=data.pink, MINT=data.paper, MONT='Inter, sans-serif'
export const BOXES = {
  bg: [0, 0, 300, 399], fun: [96, 84, 102, 44], party: [70, 130, 152, 50], photo: [69, 186, 149, 101],
  tag: [40, 296, 222, 18], bar: [28, 318, 231, 33],
};
export const PRINT_ORDER = [
  ['bg', 0, 'Background'], ['fun', 70, 'FUN'], ['party', 88, 'PARTY'], ['photo', 118, 'Photo, two friends'],
  ['tag', 148, 'RETURN TO YOUR YOUTH'], ['bar', 170, '23:00-06:00, 31.07'],
];

export default function Print({f}) {
  const from=470
  const at = (k) => from + (PRINT_ORDER.find((p) => p[0] === k)?.[1] ?? 0);
  const pop = (k) => spring(f-at(k),60,{damping:11,stiffness:140,mass:.7});
  const bg = r(f, at('bg'), at('bg') + 34);
  const lines = r(f, from + 30, from + 80);
  const glow = r(f, at('photo'), at('photo') + 40);
  const scaleAt = (k, cx,cy) => `translate(${cx} ${cy}) scale(${pop(k)}) translate(${-cx} ${-cy})`;
  return (
    <Group id="print" scale={386.5/300}>
      <defs>
        <radialGradient id="pg" cx="0.5" cy="0.5" r="0.5"><stop offset="0" stopColor="#ff7fb8" stopOpacity="0.85" /><stop offset="1" stopColor="#ff7fb8" stopOpacity="0" /></radialGradient>
        <clipPath id="bgwipe"><rect x="0" y={399 * (1 - bg)} width="300" height={399 * bg} /></clipPath>
      </defs>
      <g clipPath="url(#bgwipe)">
        <rect x="0" y="0" width="300" height="399" fill={MINT} />
        <text x="24" y="72" fontFamily={MONT} fontWeight={900} fontSize="8" letterSpacing="1.2" fill="#fff">VIBE</text>
      </g>
      <g stroke="#5ccfff" strokeWidth="0.9" fill="none">
        <line x1="-12" y1="178" x2={-12 + 330 * lines} y2={178 - 70 * lines} />
        <line x1="10" y1="150" x2={10 + 300 * lines} y2={150 + 30 * lines} />
      </g>
      <g stroke="#e8337f" strokeWidth="0.9" fill="none">
        <line x1="40" y1="196" x2={40 + 250 * lines} y2={196 - 100 * lines} />
      </g>
      <ellipse cx="146" cy="236" rx={110 * glow} ry={92 * glow} fill="url(#pg)" />
      {(['fun', 'party']).map((k) => {
        const [x, y, bw, bh] = BOXES[k];
        const size = k === 'fun' ? 50 : 56;
        const word = k === 'fun' ? data.first : data.second;
        const base = y + bh - 4;
        return (
          <g key={k} transform={scaleAt(k, x + bw / 2, y + bh / 2)} opacity={Math.min(1, pop(k) * 1.5)}>
            <text x="146" y={base + 2.5} textAnchor="middle" fontFamily={MONT} fontWeight={900} fontSize={size} fill="#c4206e" opacity="0.35">{word}</text>
            <text x="146" y={base} textAnchor="middle" fontFamily={MONT} fontWeight={900} fontSize={size} fill={PINK} stroke="#8fe0ff" strokeWidth="4" paintOrder="stroke" strokeLinejoin="round">{word}</text>
          </g>
        );
      })}
      <g transform={scaleAt('photo', 143, 236)} opacity={Math.min(1, pop('photo') * 1.4)}>
        <rect x="69" y="186" width="149" height="101" fill="#fff" />
        <Picture src="media/people.json" x="71" y="188" width="145" height="97" preserveAspectRatio="xMidYMid slice" />
      </g>
      <text x="146" y="311" textAnchor="middle" fontFamily={MONT} fontWeight={800} fontSize="14.5" fill="#fff" opacity={r(f, at('tag'), at('tag') + 20)}
        letterSpacing={4-3.8*r(f,at('tag'),at('tag')+30)}>{data.tag}</text>
      <g clipPath="url(#barclip)">
        <clipPath id="barclip"><rect x="28" y="318" width={231 * r(f, at('bar'), at('bar') + 26)} height="33" /></clipPath>
        <rect x="28" y="318" width="231" height="33" fill="#e8337f" />
        <text x="38" y="336" fontFamily={MONT} fontWeight={800} fontSize="15" fill="#fff">23:00-06:00</text>
        <text x="38" y="345" fontFamily={MONT} fontWeight={800} fontSize="4.6" fill="#fff">Communards&apos; Passage 51</text>
        <text x="249" y="342" textAnchor="end" fontFamily={MONT} fontWeight={900} fontSize="19" fill="#fff">{data.date}</text>
      </g>
    </Group>
  );
};

