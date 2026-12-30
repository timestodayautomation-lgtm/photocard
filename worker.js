// Background removal worker: runs a segmentation model fully in the browser.
import * as ort from './bg/ort.wasm.min.js';

const BASE = new URL('./bg/', import.meta.url).href;
const CHUNKS = 11, SIZE = 1024;
ort.env.wasm.wasmPaths = { mjs: BASE + 'ort-wasm-simd-threaded.js', wasm: BASE + 'ort-wasm-simd-threaded.wasm' };
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

let sessionPromise = null;

async function loadModel() {
  const parts = [];
  for (let i = 0; i < CHUNKS; i++) {
    const res = await fetch(`${BASE}model-${String(i).padStart(2, '0')}.bin`);
    if (!res.ok) throw new Error('model ' + res.status);
    parts.push(new Uint8Array(await res.arrayBuffer()));
    postMessage({ type: 'progress', value: (i + 1) / CHUNKS });
  }
  const total = parts.reduce((n, p) => n + p.length, 0);
  const all = new Uint8Array(total);
  let at = 0;
  for (const p of parts) { all.set(p, at); at += p.length; }
  return ort.InferenceSession.create(all, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
}

// Remove leftovers the model sometimes keeps: thin lines (door frames, edges) and loose specks.
// Keeps only solid regions connected to the main subject.
function cleanMask(alpha, S) {
  const n = S * S, R = 5;
  const box = (src, r, wantAll) => {          // box erosion (wantAll) or dilation, separable
    const tmp = new Uint8Array(n), out = new Uint8Array(n), need = wantAll ? 2 * r + 1 : 1;
    for (let pass = 0; pass < 2; pass++) {
      const a = pass ? tmp : src, b = pass ? out : tmp, step = pass ? S : 1;
      for (let line = 0; line < S; line++) {
        const base = pass ? line : line * S;
        let sum = 0;
        for (let i = -r; i < S + r; i++) {
          const add = i + r, drop = i - r - 1;
          if (add < S) sum += a[base + add * step]; else if (wantAll) sum += 0;
          if (drop >= 0) sum -= a[base + drop * step];
          if (i >= 0 && i < S) {
            const inside = Math.min(S - 1, i + r) - Math.max(0, i - r) + 1;
            b[base + i * step] = wantAll ? (sum >= Math.min(need, inside) ? 1 : 0) : (sum >= 1 ? 1 : 0);
          }
        }
      }
    }
    return out;
  };
  const bin = new Uint8Array(n);
  for (let j = 0; j < n; j++) bin[j] = alpha[j] > 127 ? 1 : 0;
  const core = box(bin, R, true);
  // label connected regions of the core, keep the big ones
  const label = new Int32Array(n), sizes = [0], stack = new Int32Array(n);
  let count = 0;
  for (let s = 0; s < n; s++) {
    if (!core[s] || label[s]) continue;
    let top = 0, size = 0; stack[top++] = s; label[s] = ++count;
    while (top) {
      const p = stack[--top], x = p % S; size++;
      if (x > 0 && core[p - 1] && !label[p - 1]) { label[p - 1] = count; stack[top++] = p - 1; }
      if (x < S - 1 && core[p + 1] && !label[p + 1]) { label[p + 1] = count; stack[top++] = p + 1; }
      if (p >= S && core[p - S] && !label[p - S]) { label[p - S] = count; stack[top++] = p - S; }
      if (p < n - S && core[p + S] && !label[p + S]) { label[p + S] = count; stack[top++] = p + S; }
    }
    sizes.push(size);
  }
  if (!count) return alpha;
  let biggest = 0;
  for (const v of sizes) if (v > biggest) biggest = v;
  const keep = new Uint8Array(n);
  for (let j = 0; j < n; j++) keep[j] = label[j] && sizes[label[j]] >= biggest * 0.08 ? 1 : 0;
  const grown = box(keep, R + 4, false);
  for (let j = 0; j < n; j++) if (!grown[j]) alpha[j] = 0;
  return alpha;
}

onmessage = async e => {
  const { id, rgba } = e.data;           // rgba: Uint8ClampedArray, SIZE x SIZE
  try {
    sessionPromise ??= loadModel();
    const session = await sessionPromise;
    postMessage({ type: 'working' });
    const n = SIZE * SIZE, input = new Float32Array(3 * n);
    for (let i = 0, j = 0; j < n; i += 4, j++) {
      input[j] = (rgba[i] - 128) / 256;
      input[j + n] = (rgba[i + 1] - 128) / 256;
      input[j + 2 * n] = (rgba[i + 2] - 128) / 256;
    }
    const feeds = { [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]) };
    const out = (await session.run(feeds))[session.outputNames[0]].data;
    const alpha = new Uint8ClampedArray(n);
    for (let j = 0; j < n; j++) alpha[j] = out[j] * 255;
    cleanMask(alpha, SIZE);
    postMessage({ type: 'done', id, alpha }, [alpha.buffer]);
  } catch (err) {
    sessionPromise = null;
    postMessage({ type: 'error', id, message: String(err && err.message || err) });
  }
};
