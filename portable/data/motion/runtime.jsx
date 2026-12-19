// SPDX-License-Identifier: GPL-3.0-only
import React from 'react';
import * as ui from './ui.jsx';
import * as graphics from './graphics.jsx';
import {renderToStaticMarkup} from 'react-dom/server';

function tween(frame, start, end, from = 0, to = 1) {
  if (!(end > start)) throw Error('tween needs end > start');
  const t = Math.min(1, Math.max(0, (frame - start) / (end - start)));
  return from + (to - from) * t;
}

function ease(t) {
  return t * t * (3 - 2 * t);
}

// One fresh VM per requested frame, including arbitrary seeks. No browser,
// timers, Node, filesystem, or native callbacks in the scene context.
Object.assign(globalThis, {React, tween, ease});
Math.random = () => { throw Error('Use deterministic values instead of Math.random()'); };
globalThis.Date = undefined;

// Module names resolve only inside the immutable project snapshot. The loader
// has no bridge to native require, disk or package installation.
globalThis.renderProject = (modules, props) => {
  const cache = new Map();
  function load(specifier, parent) {
    if (specifier === 'wunjo') return graphics;
    if (specifier === 'wunjo/ui') return ui;
    if (specifier === 'react') return React;
    if (!/^\.\.?\//.test(specifier)) throw Error('Use a relative import for ' + specifier);
    const parts = parent.split('/').slice(0, -1);
    for (const part of specifier.split('/')) {
      if (part === '..') {
        if (!parts.length) throw Error('Import outside scene folder');
        parts.pop();
      } else if (part && part !== '.') parts.push(part);
    }
    const base = parts.join('/');
    const name = ['', '.jsx', '.js', '.json'].map(ext => base + ext)
      .find(key => Object.hasOwn(modules, key));
    if (!name) throw Error('Missing module ' + specifier + ' from ' + parent);
    if (cache.has(name)) return cache.get(name);
    const exports = {};
    cache.set(name, exports);
    try {
      modules[name](exports, child => load(child, name));
    } catch (error) {
      throw Error(name + ' / ' + error.message);
    }
    return exports;
  }
  const entry = load('./Scene.jsx', '');
  return renderToStaticMarkup(React.createElement(entry.default, props));
};
