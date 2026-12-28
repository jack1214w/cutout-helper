/* 去背核心：在背景執行緒跑模型，照片只留在這台裝置的記憶體裡 */
import * as ort from './vendor/ort/ort.wasm.min.mjs';

ort.env.logLevel = 'error';
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;

const CACHE = 'cutout-models-1';
const MODELS = {
  fine: { url: './models/isnet-q8.onnx', bytes: 45902969, size: 768, mean: [.5, .5, .5], std: [1, 1, 1] },
  fast: { url: './models/u2netp.onnx', bytes: 4574861, size: 320, mean: [.485, .456, .406], std: [.229, .224, .225] }
};
/* 執行引擎也自己下載，這樣才有進度可看，也能存進快取 */
const ENGINE = { url: './vendor/ort/ort-wasm-simd-threaded.wasm', bytes: 14848852 };
const sessions = {};

async function openCache() {
  try { return self.caches ? await caches.open(CACHE) : null; } catch { return null; }
}

async function fetchModel(m) {
  const url = new URL(m.url, import.meta.url).href;
  const cache = await openCache();
  const hit = cache && await cache.match(url).catch(() => null);
  if (hit) {
    const buf = new Uint8Array(await hit.arrayBuffer());
    if (buf.length === m.bytes) return buf;
    await cache.delete(url);
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error('模型下載失敗（HTTP ' + res.status + '）');
  const out = new Uint8Array(m.bytes);
  const reader = res.body.getReader();
  let at = 0, shown = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > m.bytes) throw new Error('模型檔案大小不對，請重新整理再試一次');
    out.set(value, at);
    at += value.length;
    if (at - shown > 300000 || at === m.bytes) { shown = at; postMessage({ type: 'download', loaded: at, total: m.bytes }); }
  }
  if (at !== m.bytes) throw new Error('模型沒有下載完整，請檢查網路後再試一次');
  /* 存不進快取（空間不足、無痕視窗）不影響這次使用 */
  if (cache) await cache.put(url, new Response(out)).catch(() => {});
  return out;
}

async function getSession(mode) {
  if (sessions[mode]) return sessions[mode];
  if (!ort.env.wasm.wasmBinary) ort.env.wasm.wasmBinary = await fetchModel(ENGINE);
  const data = await fetchModel(MODELS[mode]);
  postMessage({ type: 'stage', stage: 'prepare' });
  return sessions[mode] = await ort.InferenceSession.create(data, { executionProviders: ['wasm'], logSeverityLevel: 3 });
}

async function predict(mode, rgba) {
  const m = MODELS[mode], session = await getSession(mode);
  postMessage({ type: 'stage', stage: 'run' });
  const out = session.outputNames[0];
  const res = await session.run({ [session.inputNames[0]]: toTensor(new Uint8ClampedArray(rgba), m) }, [out]);
  return normalize(res[out].data);
}

function toTensor(rgba, m) {
  const n = m.size * m.size, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) x[c * n + i] = (rgba[i * 4 + c] / 255 - m.mean[c]) / m.std[c];
  return new ort.Tensor('float32', x, [1, 3, m.size, m.size]);
}

/* 把模型輸出拉到 0～1，並清掉很淡的殘影 */
function normalize(d) {
  let lo = Infinity, hi = -Infinity;
  for (const v of d) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const range = hi - lo, out = new Float32Array(d.length);
  if (hi < .1 || range < 1e-6) return out;
  for (let i = 0; i < d.length; i++) {
    const v = ((d[i] - lo) / range - .06) / .88;
    out[i] = v < 0 ? 0 : v > 1 ? 1 : v;
  }
  return out;
}

function resize(src, n, w, h) {
  const out = new Float32Array(w * h);
  const xs = new Int32Array(w), xf = new Float32Array(w);
  for (let x = 0; x < w; x++) {
    const p = Math.min(n - 1, Math.max(0, (x + .5) * n / w - .5));
    xs[x] = Math.min(n - 2, p | 0); xf[x] = p - xs[x];
  }
  for (let y = 0; y < h; y++) {
    const p = Math.min(n - 1, Math.max(0, (y + .5) * n / h - .5));
    const y0 = Math.min(n - 2, p | 0), fy = p - y0, a = y0 * n, b = a + n;
    for (let x = 0; x < w; x++) {
      const i = xs[x], f = xf[x];
      const t = src[a + i] * (1 - f) + src[a + i + 1] * f;
      const u = src[b + i] * (1 - f) + src[b + i + 1] * f;
      out[y * w + x] = t * (1 - fy) + u * fy;
    }
  }
  return out;
}

function blur(src, w, h, r, tmp, out) {
  for (let y = 0; y < h; y++) {
    const o = y * w; let sum = 0, cnt = 0;
    for (let x = 0; x < Math.min(r, w); x++) { sum += src[o + x]; cnt++; }
    for (let x = 0; x < w; x++) {
      if (x + r < w) { sum += src[o + x + r]; cnt++; }
      if (x - r - 1 >= 0) { sum -= src[o + x - r - 1]; cnt--; }
      tmp[o + x] = sum / cnt;
    }
  }
  const sum = new Float64Array(w); let cnt = 0;
  for (let y = 0; y < Math.min(r, h); y++) { for (let x = 0; x < w; x++) sum[x] += tmp[y * w + x]; cnt++; }
  for (let y = 0; y < h; y++) {
    if (y + r < h) { const o = (y + r) * w; for (let x = 0; x < w; x++) sum[x] += tmp[o + x]; cnt++; }
    if (y - r - 1 >= 0) { const o = (y - r - 1) * w; for (let x = 0; x < w; x++) sum[x] -= tmp[o + x]; cnt--; }
    const o = y * w;
    for (let x = 0; x < w; x++) out[o + x] = sum[x] / cnt;
  }
}

/* 大片的半透明通常是模型沒把握，不是真的透明：整片補滿或去掉，細毛和邊緣不動 */
function settle(a, n) {
  const mid = new Float32Array(a.length), tmp = new Float32Array(a.length), dens = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) mid[i] = a[i] > .06 && a[i] < .94 ? 1 : 0;
  blur(mid, n, n, Math.round(n / 45), tmp, dens);
  for (let i = 0; i < a.length; i++) {
    let t = Math.min(1, Math.max(0, (dens[i] - .5) / .35));
    if (!t) continue;
    t = t * t * (3 - 2 * t);
    a[i] += t * (Math.min(1, Math.max(0, (a[i] - .15) / .2)) - a[i]);
  }
  return a;
}

/* 半透明的邊緣會混到舊背景的顏色，這裡估算主角原本的顏色，避免留下一圈雜邊 */
function applyAlpha(px, a, w, h) {
  const n = w * h, r = Math.max(4, Math.round(Math.max(w, h) / 70));
  const src = new Float32Array(n), tmp = new Float32Array(n);
  const ba = new Float32Array(n), bf = new Float32Array(n), bi = new Float32Array(n);
  blur(a, w, h, r, tmp, ba);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < n; i++) src[i] = px[i * 4 + c];
    blur(src, w, h, r, tmp, bi);
    for (let i = 0; i < n; i++) src[i] *= a[i];
    blur(src, w, h, r, tmp, bf);
    for (let i = 0; i < n; i++) {
      const al = a[i];
      if (al < .01 || al > .99) continue;
      const F = bf[i] / Math.max(ba[i], 1e-4), B = (bi[i] - bf[i]) / Math.max(1 - ba[i], 1e-4);
      const v = F + al * (px[i * 4 + c] - al * F - (1 - al) * B);
      px[i * 4 + c] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
  }
  let total = 0;
  for (let i = 0; i < n; i++) { px[i * 4 + 3] = Math.round(a[i] * 255); total += a[i]; }
  return total / n;
}

/* 精細模型的邊緣漂亮，但偶爾會漏掉身體；快速模型抓整體範圍比較穩。
   所以用快速模型「很有把握的內部」補滿，邊緣仍以精細模型為準 */
function fillInside(fine, fast) {
  const n = MODELS.fast.size, big = MODELS.fine.size;
  const tmp = new Float32Array(n * n), soft = new Float32Array(n * n);
  blur(fast, n, n, 5, tmp, soft);
  const inside = resize(soft, n, big, big);
  for (let i = 0; i < fine.length; i++) {
    const t = Math.min(1, Math.max(0, (inside[i] - .84) / .12));
    if (t > fine[i]) fine[i] = t;
  }
  return fine;
}

onmessage = async ({ data: job }) => {
  try {
    let mask = await predict('fast', job.small.fast), n = MODELS.fast.size;
    if (job.mode === 'fine') {
      mask = fillInside(await predict('fine', job.small.fine), mask);
      n = MODELS.fine.size;
    }
    postMessage({ type: 'stage', stage: 'edge' });
    const px = new Uint8ClampedArray(job.full);
    const coverage = applyAlpha(px, resize(settle(mask, n), n, job.w, job.h), job.w, job.h);
    postMessage({ type: 'done', pixels: px.buffer, coverage }, [px.buffer]);
  } catch (e) {
    postMessage({ type: 'error', message: String(e && e.message || e) });
  }
};
