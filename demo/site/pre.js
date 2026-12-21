// ChromaticMind browser preprocessing: a JavaScript port of features() in model.py
// and full_view() in scene_model.py (Pillow bilinear resampling, Pillow HSV, Pillow L).
// Written with AI assistance (Claude, Anthropic) for the team's demo.
const CM = (() => {
  const CLASSES = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"];

  // Python's round(): half to even
  const pyRound = x => { const f = Math.floor(x), d = x - f; return d > .5 ? f + 1 : d < .5 ? f : (f % 2 === 0 ? f : f + 1); };

  // Pillow precompute_coeffs for the bilinear (triangle) filter
  function coeffs(inSize, in0, in1, outSize) {
    const scale = (in1 - in0) / outSize, fs = Math.max(scale, 1), support = fs, ss = 1 / fs;
    const list = [];
    for (let xx = 0; xx < outSize; xx++) {
      const center = in0 + (xx + .5) * scale;
      const xmin = Math.max(Math.trunc(center - support + .5), 0);
      const xmax = Math.min(Math.trunc(center + support + .5), inSize) - xmin;
      const k = new Float64Array(Math.max(xmax, 0)); let ww = 0;
      for (let x = 0; x < xmax; x++) { let t = Math.abs((x + xmin - center + .5) * ss); const w = t < 1 ? 1 - t : 0; k[x] = w; ww += w; }
      if (ww) for (let x = 0; x < xmax; x++) k[x] /= ww;
      list.push([xmin, k]);
    }
    return list;
  }
  const clip8 = v => { v = Math.round(v); return v < 0 ? 0 : v > 255 ? 255 : v; };

  // img: {w,h,d: Uint8Array RGB}; box in source pixels
  function resize(img, W, H, box) {
    box = box || [0, 0, img.w, img.h];
    let cur = img;
    if (W !== img.w || box[0] !== 0 || box[2] !== img.w) {
      const cx = coeffs(img.w, box[0], box[2], W);
      const y0 = Math.max(0, Math.floor(box[1])), y1 = Math.min(img.h, Math.ceil(box[3]) + 1);
      const out = new Uint8Array(W * img.h * 3);
      for (let y = y0; y < y1; y++) for (let x = 0; x < W; x++) {
        const [xmin, k] = cx[x]; let r = 0, g = 0, b = 0;
        for (let i = 0; i < k.length; i++) { const p = (y * img.w + xmin + i) * 3; r += img.d[p] * k[i]; g += img.d[p + 1] * k[i]; b += img.d[p + 2] * k[i]; }
        const o = (y * W + x) * 3; out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
      }
      cur = { w: W, h: img.h, d: out };
    }
    if (H !== img.h || box[1] !== 0 || box[3] !== img.h) {
      const cy = coeffs(cur.h, box[1], box[3], H), out = new Uint8Array(W * H * 3);
      for (let y = 0; y < H; y++) { const [ymin, k] = cy[y];
        for (let x = 0; x < W; x++) { let r = 0, g = 0, b = 0;
          for (let i = 0; i < k.length; i++) { const p = ((ymin + i) * W + x) * 3; r += cur.d[p] * k[i]; g += cur.d[p + 1] * k[i]; b += cur.d[p + 2] * k[i]; }
          const o = (y * W + x) * 3; out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b); } }
      cur = { w: W, h: H, d: out };
    }
    return cur;
  }
  // Image.reduce (box average, partial edge boxes)
  function reduce(img, fx, fy) {
    const W = Math.ceil(img.w / fx), H = Math.ceil(img.h / fy), out = new Uint8Array(W * H * 3);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let r = 0, g = 0, b = 0, n = 0;
      for (let j = y * fy; j < Math.min(img.h, (y + 1) * fy); j++) for (let i = x * fx; i < Math.min(img.w, (x + 1) * fx); i++) {
        const p = (j * img.w + i) * 3; r += img.d[p]; g += img.d[p + 1]; b += img.d[p + 2]; n++; }
      const o = (y * W + x) * 3; out[o] = Math.round(r / n); out[o + 1] = Math.round(g / n); out[o + 2] = Math.round(b / n);
    }
    return { w: W, h: H, d: out };
  }
  // Image.thumbnail((240,240), BILINEAR) with reducing_gap=2
  function thumbnail(img, size = 240) {
    let x = size, y = size; const aspect = img.w / img.h;
    const ra = (n, key) => Math.max([Math.floor(n), Math.ceil(n)].sort((a, b) => key(a) - key(b))[0], 1);
    if (x / y >= aspect) x = ra(y * aspect, n => Math.abs(aspect - n / y)); else y = ra(x / aspect, n => n === 0 ? 0 : Math.abs(aspect - x / n));
    if (x >= img.w && y >= img.h) return img;
    const fx = Math.floor(img.w / x / 2) || 1, fy = Math.floor(img.h / y / 2) || 1;
    if (fx > 1 || fy > 1) { const r = reduce(img, fx, fy); return resize(r, x, y, [0, 0, img.w / fx, img.h / fy]); }
    return resize(img, x, y);
  }
  // Pillow convert("L")
  function gray(img) {
    const d = new Uint8Array(img.d.length);
    for (let i = 0; i < d.length; i += 3) { const L = (img.d[i] * 19595 + img.d[i + 1] * 38470 + img.d[i + 2] * 7471 + 0x8000) >> 16; d[i] = d[i + 1] = d[i + 2] = L; }
    return { w: img.w, h: img.h, d };
  }
  // Pillow rgb2hsv (uint8 output)
  function hsv8(r, g, b) {
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    if (mx === mn) return [0, 0, mx];
    const cr = mx - mn, s = cr / mx, rc = (mx - r) / cr, gc = (mx - g) / cr, bc = (mx - b) / cr;
    let h = r === mx ? bc - gc : g === mx ? 2 + rc - bc : 4 + gc - rc; h /= 6; h -= Math.floor(h);
    return [Math.min(255, Math.trunc(h * 255)), Math.min(255, Math.trunc(s * 255)), mx];
  }
  const lin = c => c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4;
  const fL = t => t > (6 / 29) ** 3 ? Math.cbrt(t) : t / (3 * (6 / 29) ** 2) + 4 / 29;

  // 16 color measurements, as in model.features()
  function colorFeatures(img) {
    const s = thumbnail(img), n = s.w * s.h;
    let lsum = 0, lsq = 0, ssum = 0, warm = 0; const hist = new Float64Array(12);
    for (let i = 0; i < s.d.length; i += 3) {
      const R = s.d[i], G = s.d[i + 1], B = s.d[i + 2], [h8, s8] = hsv8(R, G, B), hue = h8 / 255, sat = s8 / 255;
      const lum = .2126 * lin(R / 255) + .7152 * lin(G / 255) + .0722 * lin(B / 255), L = (116 * fL(lum) - 16) / 100;
      lsum += L; lsq += L * L; ssum += sat;
      if (hue <= 1 / 6 || hue >= 11 / 12) warm += sat;
      for (let k = 0; k < 12; k++) { let t = hue - k / 12 + .5; t -= Math.floor(t); hist[k] += sat * Math.max(0, 1 - 12 * Math.abs(t - .5)); }
    }
    const lm = lsum / n;
    return Float32Array.from([lm, ssum / n, warm / n, Math.sqrt(Math.max(0, lsq / n - lm * lm)), ...Array.from(hist, v => v / n)]);
  }
  const MEAN = [.485, .456, .406], STD = [.229, .224, .225];
  function toTensor(img) {
    const n = img.w * img.h, t = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) t[c * n + i] = (img.d[i * 3 + c] / 255 - MEAN[c]) / STD[c];
    return t;
  }
  function centerCrop(img) {
    const m = Math.min(img.w, img.h), W = pyRound(img.w * 256 / m), H = pyRound(img.h * 256 / m);
    const r = resize(img, W, H), x = Math.floor((W - 224) / 2), y = Math.floor((H - 224) / 2), d = new Uint8Array(224 * 224 * 3);
    for (let j = 0; j < 224; j++) d.set(r.d.subarray(((y + j) * W + x) * 3, ((y + j) * W + x + 224) * 3), j * 224 * 3);
    return toTensor({ w: 224, h: 224, d });
  }
  const wholeView = img => toTensor(resize(img, 224, 224));

  // Trained ANFIS (Fuzzy module in model.py), evaluated directly
  function anfisParts(P, c) {
    const centers = P.shift.map(r => r.map((s, l) => [.15, .5, .85][l] + .14 * Math.tanh(s)));
    const sigma = P.width.map(r => r.map(w => .08 + .35 / (1 + Math.exp(-w))));
    const logmu = [0, 1, 2].map(d => [0, 1, 2].map(l => -.5 * ((c[d] - centers[d][l]) / sigma[d][l]) ** 2));
    const z = P.grid.map(g => g.reduce((s, l, d) => s + logmu[d][l], 0));
    const strength = softmax(z), inp = [c[0], c[1], c[2], 1];
    const ruleLogits = P.local.map(R => CLASSES.map((_, e) => inp.reduce((s, x, k) => s + x * R[k][e], 0)));
    const logits = CLASSES.map((_, e) => strength.reduce((s, w, r) => s + w * ruleLogits[r][e], 0));
    return { probs: softmax(logits), strength, centers, sigma, ruleVotes: ruleLogits.map(softmax) };
  }
  function softmax(a) { const m = Math.max(...a), e = a.map(x => Math.exp(x - m)), s = e.reduce((p, x) => p + x, 0); return e.map(x => x / s); }
  function jsd(p, q) { let s = 0; for (let i = 0; i < p.length; i++) { const a = Math.max(p[i], 1e-10), b = Math.max(q[i], 1e-10), m = (a + b) / 2; s += .5 * (a * Math.log(a / m) + b * Math.log(b / m)); } return s; }

  return { CLASSES, resize, thumbnail, gray, colorFeatures, centerCrop, wholeView, anfisParts, softmax, jsd, pyRound };
})();
if (typeof module !== "undefined") module.exports = CM;
