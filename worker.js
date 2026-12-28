/* 去背核心：在背景執行緒跑模型，照片只留在這台裝置的記憶體裡 */
import * as ort from './vendor/ort/ort.wasm.min.mjs';

ort.env.logLevel = 'error';
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;

const CACHE = 'cutout-models-1';
/* 大檔由 jsDelivr 傳送，固定在某一次提交，內容不會再變。
   換模型時：先推新檔案，再更新這裡的提交編號、大小和 sha256 */
const CDN = 'https://cdn.jsdelivr.net/gh/jack1214w/cutout-helper@8775f973f7fe54a27ccc2a094800722a49cf8cef/';
const HERE = new URL('./', import.meta.url).href;
const STALL_MS = 10000;
const ASSETS = {
  engine: { key: 'vendor/ort/ort-wasm-simd-threaded.wasm', parts: [
    ['vendor/ort/ort-wasm-simd-threaded.wasm', 14848852, '4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d']] },
  fast: { key: 'models/u2netp.onnx', parts: [
    ['models/u2netp.onnx', 4574861, '309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8']] },
  fine: { key: 'models/isnet-q8.onnx', parts: [
    ['models/isnet-q8.parta.bin', 15400000, '35ec8ce9613788b8d4e37fbb4684d15d7b29e3185d9eeffe13ad50943a68fca1'],
    ['models/isnet-q8.partb.bin', 15400000, '6bac061536cf2867471e6871b9f7ef0223de5bd179f3239ae274d1df6249fc00'],
    ['models/isnet-q8.partc.bin', 15102969, 'bdd0c3f9e54df0a4028b0d1acc9407e07a7af153e238c2ed2dd72543295ae95f']] }
};
const MODELS = {
  fine: { size: 768, mean: [.5, .5, .5], std: [1, 1, 1] },
  fast: { size: 320, mean: [.485, .456, .406], std: [.229, .224, .225] }
};
const sessions = {};
const sizeOf = asset => asset.parts.reduce((s, p) => s + p[1], 0);

async function openCache() {
  try { return self.caches ? await caches.open(CACHE) : null; } catch { return null; }
}

async function sha256(bytes) {
  const d = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(d)].map(b => b.toString(16).padStart(2, '0')).join('');
}

/* 下載一塊並核對大小與指紋。太久沒有新資料就放棄，不讓學生一直等 */
async function download(url, out, hash, onBytes, stallMs) {
  const stop = new AbortController();
  let timer;
  const alive = () => { clearTimeout(timer); if (stallMs) timer = setTimeout(() => stop.abort(), stallMs); };
  try {
    alive();
    const res = await fetch(url, { signal: stop.signal, credentials: 'omit', referrerPolicy: 'no-referrer' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader();
    let at = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      alive();
      if (at + value.length > out.length) { stop.abort(); throw new Error('檔案大小不對'); }
      out.set(value, at);
      at += value.length;
      onBytes(at);
    }
    if (at !== out.length) throw new Error('沒有下載完整');
  } finally { clearTimeout(timer); }
  if (hash && await sha256(out) !== hash) throw new Error('檔案指紋不符');
}

async function getPart([path, , hash], out, onBytes) {
  /* 不是 https 的環境（例如區網）沒有核對指紋的功能，就只用自己網站上的檔案 */
  const canCheck = !!(self.crypto && crypto.subtle);
  if (canCheck) {
    try { return await download(CDN + path, out, hash, onBytes, STALL_MS); }
    catch (e) { console.warn('jsDelivr 下載失敗，改用自己的網站：' + path + '（' + (e.message || e) + '）'); onBytes(0); }
  }
  try { await download(HERE + path, out, canCheck && hash, onBytes, 0); }
  catch (e) { throw new Error('去背工具下載失敗，請檢查網路後再試一次（' + (e.message || e) + '）'); }
}

/* 一次把缺的檔案都抓下來，進度合併成一條 */
async function loadAssets(names) {
  const cache = await openCache(), files = {}, missing = [];
  for (const name of names) {
    const asset = ASSETS[name], hit = cache && await cache.match(HERE + asset.key).catch(() => null);
    const buf = hit && new Uint8Array(await hit.arrayBuffer());
    if (buf && buf.length === sizeOf(asset)) files[name] = buf;
    else missing.push(name);
  }
  if (!missing.length) return files;
  const total = missing.reduce((s, n) => s + sizeOf(ASSETS[n]), 0), got = [];
  let last = 0;
  const jobs = [];
  for (const name of missing) {
    const buf = files[name] = new Uint8Array(sizeOf(ASSETS[name]));
    let at = 0;
    for (const part of ASSETS[name].parts) {
      const i = got.push(0) - 1;
      jobs.push(getPart(part, buf.subarray(at, at += part[1]), n => {
        got[i] = n;
        const now = Date.now(), loaded = got.reduce((a, b) => a + b, 0);
        if (now - last > 120 || loaded === total) { last = now; postMessage({ type: 'download', loaded, total }); }
      }));
    }
  }
  await Promise.all(jobs);
  /* 存不進快取（空間不足、無痕視窗）不影響這次使用 */
  if (cache) for (const name of missing) await cache.put(HERE + ASSETS[name].key, new Response(files[name])).catch(() => {});
  return files;
}

async function prepare(mode) {
  const models = (mode === 'fine' ? ['fast', 'fine'] : ['fast']).filter(m => !sessions[m]);
  if (!models.length) return;
  const files = await loadAssets(ort.env.wasm.wasmBinary ? models : ['engine', ...models]);
  postMessage({ type: 'stage', stage: 'prepare' });
  if (files.engine) ort.env.wasm.wasmBinary = files.engine;
  for (const m of models) {
    sessions[m] = await ort.InferenceSession.create(files[m], { executionProviders: ['wasm'], logSeverityLevel: 3 });
    files[m] = null;
  }
}

async function predict(mode, rgba) {
  const m = MODELS[mode], session = sessions[mode];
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

/* 精細模型的邊緣漂亮，但偶爾會漏掉身體；快速模型抓整體範圍比較穩，但會把中間的洞當成實心。
   兩者不一致的地方看顏色決定：像背景的是洞，保持透明；不像背景的是漏掉的身體，補滿 */
function fillInside(fine, fast, rgba) {
  const n = MODELS.fast.size, big = MODELS.fine.size, len = big * big;
  const soft = new Float32Array(n * n);
  blur(fast, n, n, 5, new Float32Array(n * n), soft);
  const fill = resize(soft, n, big, big), wide = resize(fast, n, big, big);
  for (let i = 0; i < len; i++) fill[i] = Math.min(1, Math.max(0, (fill[i] - .84) / .12));

  const isBg = backgroundColors(rgba, len, i => fine[i] < .05 && wide[i] < .05, i => fine[i] > .9 && wide[i] > .9);
  const open = i => fill[i] > 0 && fine[i] < .9;
  const seen = new Uint8Array(len), queue = new Int32Array(len);
  for (let s = 0; s < len; s++) {
    if (seen[s] || !open(s)) continue;
    let head = 0, tail = 0, core = 0, bg = 0;
    seen[s] = 1; queue[tail++] = s;
    while (head < tail) {
      const i = queue[head++], x = i % big;
      if (fine[i] < .3) { core++; if (isBg(i)) bg++; }
      if (x > 0 && !seen[i - 1] && open(i - 1)) { seen[i - 1] = 1; queue[tail++] = i - 1; }
      if (x < big - 1 && !seen[i + 1] && open(i + 1)) { seen[i + 1] = 1; queue[tail++] = i + 1; }
      if (i >= big && !seen[i - big] && open(i - big)) { seen[i - big] = 1; queue[tail++] = i - big; }
      if (i < len - big && !seen[i + big] && open(i + big)) { seen[i + big] = 1; queue[tail++] = i + big; }
    }
    const hole = core > 0 && bg / core > .5;
    if (!hole) for (let k = 0; k < tail; k++) { const i = queue[k]; if (fill[i] > fine[i]) fine[i] = fill[i]; }
  }
  return fine;
}

/* 統計背景和主角各有哪些顏色，回傳「這個點比較像背景嗎」 */
function backgroundColors(rgba, len, inBg, inFg) {
  const Q = 32, bin = i => (rgba[i * 4] >> 3) * Q * Q + (rgba[i * 4 + 1] >> 3) * Q + (rgba[i * 4 + 2] >> 3);
  const spread = src => {
    const out = new Float32Array(Q * Q * Q);
    let total = 0;
    for (const v of src) total += v;
    if (!total) return out;
    for (let r = 0; r < Q; r++) for (let g = 0; g < Q; g++) for (let b = 0; b < Q; b++) {
      const v = src[r * Q * Q + g * Q + b] / total;
      if (v) for (let x = Math.max(0, r - 1); x <= Math.min(Q - 1, r + 1); x++)
        for (let y = Math.max(0, g - 1); y <= Math.min(Q - 1, g + 1); y++)
          for (let z = Math.max(0, b - 1); z <= Math.min(Q - 1, b + 1); z++) out[x * Q * Q + y * Q + z] += v;
    }
    return out;
  };
  const bg = new Float32Array(Q * Q * Q), fg = new Float32Array(Q * Q * Q);
  for (let i = 0; i < len; i++) { if (inBg(i)) bg[bin(i)]++; else if (inFg(i)) fg[bin(i)]++; }
  const pb = spread(bg), pf = spread(fg);
  return i => { const k = bin(i); return pb[k] > .001 && pb[k] > pf[k]; };
}

onmessage = async ({ data: job }) => {
  try {
    await prepare(job.mode);
    let mask = await predict('fast', job.small.fast), n = MODELS.fast.size;
    if (job.mode === 'fine') {
      mask = fillInside(await predict('fine', job.small.fine), mask, new Uint8ClampedArray(job.small.fine));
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
