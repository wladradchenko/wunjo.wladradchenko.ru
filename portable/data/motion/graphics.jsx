// SPDX-License-Identifier: GPL-3.0-only
import React from 'react';

// Solve a unit step of a damped oscillator analytically, including direct seeks.
export function spring(frame, fps, {mass = 1, stiffness = 100, damping = 10} = {}) {
  if (![frame, fps, mass, stiffness, damping].every(Number.isFinite) ||
      fps <= 0 || mass <= 0 || stiffness <= 0 || damping < 0) throw Error('Invalid spring settings');
  if (frame <= 0) return 0;
  const t = frame / fps, k = stiffness / mass, a = damping / (2 * mass);
  const discriminant = a * a - k;
  if (Math.abs(discriminant) < 1e-8 * k) return 1 - (1 + a * t) * Math.exp(-a * t);
  const b = Math.sqrt(Math.abs(discriminant));
  if (discriminant < 0) return 1 - Math.exp(-a * t) * (Math.cos(b * t) + a / b * Math.sin(b * t));
  const slow = -k / (a + b), fast = -a - b;
  return 1 - (slow * Math.exp(fast * t) - fast * Math.exp(slow * t)) / (2 * b);
}

export function bezier(x1, y1, x2, y2) {
  if (![x1,y1,x2,y2].every(Number.isFinite) || x1 < 0 || x1 > 1 || x2 < 0 || x2 > 1)
    throw Error('Bezier control points require x in [0, 1]');
  const curve = (a,b,t) => 3*t*(1-t)*((1-t)*a+t*b) + t*t*t;
  return progress => {
    if (progress <= 0 || progress >= 1) return progress <= 0 ? 0 : 1;
    let lo = 0, hi = 1;
    for (let i = 0; i < 22; ++i) {
      const mid = (lo+hi)/2;
      if (curve(x1,x2,mid) < progress) lo = mid;
      else hi = mid;
    }
    return curve(y1,y2,(lo+hi)/2);
  };
}

export function Sequence({frame, start = 0, duration = Infinity, children}) {
  const local = frame - start;
  if (local < 0 || local >= duration) return null;
  return typeof children === 'function' ? children(local) : children;
}

export function Canvas({width, height, designWidth = width, designHeight = height, background, children}) {
  const scale = Math.min(width / designWidth, height / designHeight);
  if (!(scale > 0 && Number.isFinite(scale))) throw Error('Canvas needs positive dimensions');
  const x = (width - designWidth * scale) / 2, y = (height - designHeight * scale) / 2;
  return <g>
    {background && <rect width={width} height={height} fill={background}/>}
    <g transform={`translate(${x} ${y}) scale(${scale})`}>{children}</g>
  </g>;
}

export function Group({id, x = 0, y = 0, rotation = 0, scale = 1, originX = 0, originY = 0, children, ...attrs}) {
  const transform = `translate(${x+originX} ${y+originY}) rotate(${rotation}) scale(${scale}) translate(${-originX} ${-originY})`;
  return <g transform={transform} {...attrs} data-element={id}>{children}</g>;
}

export function Text({id, text, size, font, children, ...attrs}) {
  return <text data-element={id} fontSize={size} fontFamily={font} {...attrs}>{text ?? children}</text>;
}

// Native dash units also work on renderers that ignore SVG pathLength.
export function Path({id, draw = 1, length, ...attrs}) {
  if (draw <= 0) return null;
  if (draw >= 1) return <path data-element={id} {...attrs}/>;
  if (!(length > 0 && Number.isFinite(length))) throw Error('Partial paths need a positive length');
  return <path data-element={id} {...attrs} strokeDasharray={`${length} ${length}`} strokeDashoffset={(1-draw)*length}/>;
}

export function Picture({id, src, fit = 'cover', ...attrs}) {
  const mode = {cover: 'xMidYMid slice', contain: 'xMidYMid meet', stretch: 'none'}[fit];
  if (!mode || !src) throw Error('Picture needs an embedded src and a valid fit');
  return <image data-element={id} data-media={src} preserveAspectRatio={mode} {...attrs}/>;
}

export function Video({time, ...attrs}) {
  if (!Number.isFinite(time) || time < 0) throw Error('Video needs a non-negative time in seconds');
  return <Picture {...attrs} data-time={time}/>;
}

export function Blur({name, radius, children}) {
  if (!name || !Number.isFinite(radius) || radius < 0 || radius > 32)
    throw Error('Blur needs a unique name and a radius between 0 and 32');
  if (!radius) return children;
  return <>
    <defs><filter id={name}><feGaussianBlur stdDeviation={radius}/></filter></defs>
    <g filter={'url(#' + name + ')'}>{children}</g>
  </>;
}

// The source rectangle uses original design coordinates even for a reduced-resolution proxy.
export function Crop({name, x = 0, y = 0, width, height, radius = 0, view, children, id, opacity = 1}) {
  const [left, top, w, h] = view || [0, 0, width, height];
  if (!name || !(w > 0 && h > 0)) throw Error('Crop needs a unique name and a positive view');
  const destH = height ?? width*h/w;
  return <Group x={x} y={y} opacity={opacity} id={id}>
    <defs><clipPath id={name}><rect width={width} height={destH} rx={radius}/></clipPath></defs>
    <g clipPath={`url(#${name})`}>
      <g transform={`scale(${width/w} ${destH/h}) translate(${-left} ${-top})`}>{children}</g>
    </g>
  </Group>;
}
