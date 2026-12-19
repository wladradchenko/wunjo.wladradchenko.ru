// SPDX-License-Identifier: GPL-3.0-only
// Build once for the plugin archive. The editor never installs or executes Node.
const {buildSync} = require('esbuild');
const fs = require('node:fs');
const path = require('node:path');

const {metafile} = buildSync({
  entryPoints: ['compiler.js', 'runtime.jsx'],
  outdir: 'assets',
  bundle: true,
  minify: true,
  metafile: true,
  define: {'process.env.NODE_ENV': '"production"'},
  // Only the synchronous renderer is needed. Avoid the Streams API in QuickJS.
  alias: {'react-dom/server': path.resolve('node_modules/react-dom/cjs/react-dom-server-legacy.browser.production.min.js')},
});

const packages = new Set();
for (const output of Object.values(metafile.outputs)) {
  for (const file of Object.keys(output.inputs)) {
    const name = file.match(/^node_modules\/((?:@[^/]+\/)?[^/]+)/);
    if (name) packages.add(name[1]);
  }
}
const notices = [...packages].sort().map(name => {
  const dir = path.join('node_modules', name);
  const license = fs.readdirSync(dir).find(file => /^license(\.md|\.txt)?$/i.test(file));
  if (!license) throw Error('Missing license for ' + name);
  return name + '\n' + fs.readFileSync(path.join(dir, license), 'utf8');
});
fs.writeFileSync('assets/NOTICES.txt', notices.join('\n\n'));
