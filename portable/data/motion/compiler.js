// SPDX-License-Identifier: GPL-3.0-only
import {transform} from 'sucrase';

globalThis.compileScene = source => transform(source, {
  transforms: ['jsx', 'imports'],
  production: true,
  filePath: 'scene.jsx',
}).code;
