// SPDX-License-Identifier: GPL-3.0-only
export default function Bar({x, value, peak, progress, accent, size}) {
  const h = progress * 258 * value / peak;
  return <g transform={`translate(${x} 0)`} opacity={Math.min(1, progress * 4)}>
    <rect x={-size/2} y={410-h} width={size} height={h} rx={Math.min(10, h/2)} fill={accent}/>
    <text y={390-h} textAnchor="middle" fontSize={Math.min(30, size * 0.55)} fill="#fafbff">
      {Math.round(value * progress)}
    </text>
  </g>;
}
