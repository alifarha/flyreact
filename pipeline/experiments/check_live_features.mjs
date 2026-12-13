// Check the JavaScript feature port (viewer/live-features.js) against the Python extractor, frame by frame.
// First: python pipeline/experiments/dump_live_reference.py   Then: node pipeline/experiments/check_live_features.mjs
import { readFileSync } from 'node:fs';
import { FlyEyeFeatures } from '../../viewer/live-features.js';
const root = new URL('../../results/live/', import.meta.url);
for (const clip of ['test_loom_dark', 'wardogs_fps']) {
  const b = readFileSync(new URL(`grid_${clip}.f32`, root));
  const grid = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const ref = JSON.parse(readFileSync(new URL(`ref_${clip}.json`, root)));
  const fx = new FlyEyeFeatures(), err = {}, mag = {};
  for (let k = 0; k < ref.length; k++) {
    const f = fx.step(grid.subarray(k * 1200, (k + 1) * 1200));
    if (!f) continue;
    for (const key in f) { err[key] = (err[key] || 0) + Math.abs(f[key] - ref[k][key]); mag[key] = (mag[key] || 0) + Math.abs(ref[k][key]); }
  }
  const worst = Object.keys(err).map((k) => [err[k] / (mag[k] + 1e-12), k]).sort((a, b) => b[0] - a[0])[0];
  console.log(`${clip}: ${Object.keys(err).length} features x ${ref.length} frames, largest relative difference ${(worst[0] * 100).toExponential(2)} % (${worst[1]})`);
}
