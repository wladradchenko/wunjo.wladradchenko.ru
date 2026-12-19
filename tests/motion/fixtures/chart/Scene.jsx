// SPDX-License-Identifier: GPL-3.0-only
import Bar from './components/Bar';
import data from './data.json';

export default function Scene({frame, frames, width, height}) {
  const {title, values, accent} = data;
  if (!Array.isArray(values) || !values.length || values.length > 12 ||
      !values.every(v => Number.isFinite(v) && v >= 0 && v <= 9999))
    throw Error('Give values as 1 to 12 numbers between 0 and 9999');
  const step = 840 / values.length;
  const scale = Math.min(width / 1080, height / 630);
  const t = frame / Math.max(1, frames - 1);
  const intro = ease(tween(t, 0, .15));
  return <g fontFamily="sans-serif" fontWeight="bold" opacity={intro}
            transform={`translate(${width/2} ${height/2 + 28*scale*(1-intro)}) scale(${scale}) translate(-480 -240)`}>
    <rect width="960" height="480" rx="36" fill="#111a2d" fillOpacity=".96"/>
    <circle cx="64" cy="66" r="9" fill={accent}/>
    <text data-element="title" x="90" y="80" fill="white" fontSize={Math.min(42, 1200 / Math.max(1,title.length))}>{title}</text>
    {[0,1,2,3].map(i => <path key={i} d={`M60 ${410-i*86}h840`} stroke="white" strokeOpacity=".15"/>)}
    <g data-element="bars">{values.map((v, i) => {
      const start = .10 + .37 * (i / values.length);
      return <Bar key={i} x={60 + step*(i+.5)} value={v} peak={Math.max(1,...values)}
                  progress={ease(tween(t,start,start+.35))} size={Math.min(102,step*.68)}
                  accent={i === values.length-1 ? accent : '#809bff'}/>;
    })}</g>
  </g>;
}
