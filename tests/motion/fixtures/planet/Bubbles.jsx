import lettering from './bubble-lettering.json'
import {bezier} from 'wunjo'
const ease=(t,a,b)=>bezier(.25,.1,.24,1)(tween(t,a,b))
export default function Bubbles({seconds}) {
  return <g>
    <defs>
      <clipPath id="liquid-sphere">
        <circle cx={418} cy={493} r={234} />
      </clipPath>
      <radialGradient id="lit-bubble" cx="28%" cy="25%" r="76%">
        <stop stopColor="#f2ffff" />
        <stop offset=".32" stopColor="#d2fff9" stopOpacity={.95} />
        <stop offset=".74" stopColor="#8adee8" stopOpacity={.63} />
        <stop offset="1" stopColor="#e9ffff" stopOpacity={.93} />
      </radialGradient>
    </defs>
    <g clipPath="url(#liquid-sphere)">
      {lettering.map(([x, y, radius, opacity], i) => {
        const phase = (i * .61803399) % 1;
        const start = .18 + (x - 277) * .0024 + phase * .43;
        const progress = ease(seconds, start, start + .98);
        const drift = 1 - progress;
        const cx = x + drift * (35 * Math.sin(i * .79) - 17)
          + Math.sin(seconds * 2.2 + phase * 6.28 + y * .06) * .34;
        const cy = y + drift * (27 + phase * 56)
          + Math.sin(seconds * 2.7 + x * .034) * .56;
        const r = radius * (.54 + .46 * progress);
        const visibility = ease(seconds, start, start + .24) * opacity;
        return (
          <g key={i} opacity={visibility}>
            <circle cx={cx + .31} cy={cy + .64} r={r + .31} fill="#103f73" opacity={.69} />
            <circle cx={cx} cy={cy} r={r} fill="url(#lit-bubble)" />
          </g>
        );
      })}
    </g>
  </g>
}
