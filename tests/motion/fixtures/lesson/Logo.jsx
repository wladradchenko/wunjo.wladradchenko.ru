import paths from './paths.json'

// Original transition timing. Solve the cubic Bezier x(t) for the elapsed fraction.
function reveal(time, start, end) {
  const x = tween(time, start, end)
  if (x === 0 || x === 1) return x
  let lo = 0, hi = 1
  for (let i = 0; i < 18; ++i) {
    const t = (lo + hi) / 2, u = 1 - t
    if (3*u*u*t*.3 + 3*u*t*t*.2 + t*t*t < x) lo = t
    else hi = t
  }
  return ease((lo + hi) / 2)
}

export default function Logo({ time, data }) {
  const stroke = reveal(time, .03, .51)
  const upper = reveal(time, .29, .65)
  const lower = reveal(time, .38, .75)
  const slide = reveal(time, .47, 1.02)
  const word = reveal(time, .58, 1.08)
  const out = reveal(time, 1.36, 1.91)
  const scale = data.scale
  return <g transform={`translate(0 ${-9*out}) scale(${scale}) translate(-99.4755 -46.625)`} opacity={1-out}>
    <defs>
      <mask id="stroke" maskUnits="userSpaceOnUse" x="0" y="0" width="68" height="94">
        <path d="M15 65L53 27" fill="none" stroke="white" strokeWidth="40" strokeLinecap="round"
          strokeDasharray="53.74 53.74" strokeDashoffset={53.74*(1-stroke)}/>
      </mask>
      <clipPath id="reveal"><rect x="80" y="0" width={118.951*word} height="93.25"/></clipPath>
    </defs>
    <g data-element="symbol" transform={`translate(${(1-slide)*107/scale} 0)`} fill={data.symbol}>
      <path d={paths[0]} mask="url(#stroke)" opacity={reveal(time,.03,.22)}/>
      <path d={paths[1]} opacity={upper} transform={`translate(${-9*(1-upper)} ${-9*(1-upper)})`}/>
      <path d={paths[2]} opacity={lower} transform={`translate(${9*(1-lower)} ${9*(1-lower)})`}/>
    </g>
    {word > 0 && <g data-element="word" opacity={word} fill={data.word} clipPath="url(#reveal)">
      <path d={paths[3]} opacity=".8"/>
      <path d={paths[4]}/>
    </g>}
  </g>
}
