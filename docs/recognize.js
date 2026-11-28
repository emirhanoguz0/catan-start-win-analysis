// Fotoğraftan temel oyun haritası, tamamen tarayıcıda. Hexpert'in tanıma hattının JavaScript karşılığı
// (Hexpert/app/lib/recognition: homography, crops, recognizer, assignment):
// 4 köşe karonun merkezi -> perspektif dönüşümü -> her karodan düz kesim -> Hexpert'in TFLite karo ve pul
// modelleri (tfjs-tflite, WebAssembly) -> pul 4 yönde okunup ortalanır -> 18 sayı Macar yöntemiyle dağıtılır
// -> emin olunmayan karolar işaretlenir. Liman modeli yok: limanlar elle eklenir.
// Saf kısımlar (hungarian, assignNumbers, decide) node ile test edilir: tests/test_pages.py.
(function (root) {
  const SQ3 = Math.sqrt(3);
  const DIRS = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]];
  const LAND = [];
  for (let q = -2; q <= 2; q++) for (let r = -2; r <= 2; r++) if (Math.abs(q + r) <= 2) LAND.push([q, r]);
  const NUMBERS = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12];
  const TERRAIN_LIMITS = { forest: 4, hills: 3, pasture: 4, fields: 4, mountains: 3, desert: 1 };
  const TILE_CROP = 128, TILE_SPAN = 2.0, TOKEN_SPAN = 0.9, MAX_OUTSIDE = 0.2;  // hex kenarı = 1 (crops.dart)
  const TOKEN_MARGIN = 6.0, TOKEN_FLOOR = 0.3;  // recognizer.dart; Hexpert/training/eval_tokens.py ile seçildi

  const center = h => [SQ3 * (h[0] + h[1] / 2), 1.5 * h[1]];
  function anchors() {  // dört köşegen yönünde en uçtaki kara karoları (template.dart)
    const ext = (sx, sy) => LAND.reduce((a, b) => (sx * center(b)[0] + sy * center(b)[1] > sx * center(a)[0] + sy * center(a)[1] ? b : a));
    return [ext(-1, -1), ext(1, -1), ext(1, 1), ext(-1, 1)];
  }

  function homography(src, dst) {  // şablon -> görsel; tekil ya da çaprazsa null
    const orient = q => {
      let sign = 0;
      for (let i = 0; i < 4; i++) {
        const a = q[i], b = q[(i + 1) % 4], c = q[(i + 2) % 4];
        const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if (Math.abs(cross) < 1e-9) return 0;
        const s = cross > 0 ? 1 : -1;
        if (sign && s !== sign) return 0;
        sign = s;
      }
      return sign;
    };
    const o = orient(src);
    if (!o || o !== orient(dst)) return null;
    const m = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      m.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]);
    }
    for (let c = 0; c < 8; c++) {
      let p = c;
      for (let r = c + 1; r < 8; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
      if (Math.abs(m[p][c]) < 1e-12) return null;
      [m[p], m[c]] = [m[c], m[p]];
      for (let r = 0; r < 8; r++) if (r !== c) { const f = m[r][c] / m[c][c]; for (let k = c; k <= 8; k++) m[r][k] -= f * m[c][k]; }
    }
    const h = m.map((row, i) => row[8] / row[i]);
    return ([x, y]) => { const w = h[6] * x + h[7] * y + 1; return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w]; };
  }

  // `c` çevresinde `span` genişliğindeki kare, n x n çift doğrusal (RGB 0-255, Float32); %20'den fazlası dışarıdaysa null.
  function sample(img, H, c, span, n) {
    const { width: W, height: Hh, data } = img, out = new Float32Array(n * n * 3);
    let missed = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const [qx, qy] = H([c[0] + ((x + 0.5) / n - 0.5) * span, c[1] + ((y + 0.5) / n - 0.5) * span]);
      const fx = qx - 0.5, fy = qy - 0.5, x0 = Math.floor(fx), y0 = Math.floor(fy);
      if (x0 < 0 || y0 < 0 || x0 + 1 >= W || y0 + 1 >= Hh) { missed++; continue; }
      const ax = fx - x0, ay = fy - y0, i = (y0 * W + x0) * 4, row = W * 4, o = (y * n + x) * 3;
      for (let k = 0; k < 3; k++) {
        const top = data[i + k] * (1 - ax) + data[i + 4 + k] * ax;
        const bottom = data[i + row + k] * (1 - ax) + data[i + row + 4 + k] * ax;
        out[o + k] = Math.round(top * (1 - ay) + bottom * ay);
      }
    }
    return missed > n * n * MAX_OUTSIDE ? null : out;
  }

  function rotate(crop, n) {  // saat yönünde 90°
    const out = new Float32Array(crop.length);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++)
      for (let k = 0; k < 3; k++) out[(x * n + (n - 1 - y)) * 3 + k] = crop[(y * n + x) * 3 + k];
    return out;
  }

  function hungarian(cost) {  // kare maliyet matrisinde en ucuz atama: satır i -> sütun out[i]
    const n = cost.length, INF = Infinity;
    const u = Array(n + 1).fill(0), v = Array(n + 1).fill(0), p = Array(n + 1).fill(0), way = Array(n + 1).fill(0);
    for (let i = 1; i <= n; i++) {
      p[0] = i;
      let j0 = 0;
      const minv = Array(n + 1).fill(INF), used = Array(n + 1).fill(false);
      do {
        used[j0] = true;
        const i0 = p[j0];
        let delta = INF, j1 = 0;
        for (let j = 1; j <= n; j++) if (!used[j]) {
          const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
          if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
          if (minv[j] < delta) { delta = minv[j]; j1 = j; }
        }
        for (let j = 0; j <= n; j++) { if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta; }
        j0 = j1;
      } while (p[j0] !== 0);
      do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
    }
    const out = Array(n);
    for (let j = 1; j <= n; j++) out[p[j] - 1] = j - 1;
    return out;
  }

  // probs: her sayılı karo için {etiket: olasılık}. Sayılar adetlerine uyarak en olası biçimde dağıtılır.
  // Pay = karo başka sayıya zorlanınca toplam log-olasılığın düşüşü (küçükse başka dağılım neredeyse aynı olası).
  function assignNumbers(probs, pool = NUMBERS) {
    const rows = probs.length, n = Math.max(rows, pool.length);
    const numOf = j => (j < pool.length ? pool[j] : null);
    const cost = [];
    for (let i = 0; i < n; i++) cost.push(Array.from({ length: n }, (_, j) =>
      i >= rows ? 0 : -Math.log(Math.max(probs[i][numOf(j) === null ? "none" : String(numOf(j))] || 0, 1e-9))));
    const total = (c, a) => a.reduce((s, j, i) => s + c[i][j], 0);
    const best = hungarian(cost), base = total(cost, best);
    const numbers = [], margin = [], prob = [];
    for (let i = 0; i < rows; i++) numbers.push(numOf(best[i]));
    for (let i = 0; i < rows; i++) {
      const forced = cost.map(r => r.slice());
      for (let j = 0; j < n; j++) if (numOf(j) === numbers[i]) forced[i][j] = 1e6;
      margin.push(total(forced, hungarian(forced)) - base);
      prob.push(probs[i][numbers[i] === null ? "none" : String(numbers[i])] || 0);
    }
    return { numbers, margin, prob };
  }

  // hexes: kesimi alınabilen kara karoları; tileProbs/tokenProbs: aynı sırayla {etiket: olasılık}.
  // outside: kadraj dışı karolar. Döner {tiles: [{q,r,terrain,number}], flagged: ["q,r"]}.
  function decide(hexes, tileProbs, tokenProbs, outside, tileThreshold) {
    const hk = h => h[0] + "," + h[1], out = {}, flagged = new Set(outside.map(hk));
    for (const h of LAND) out[hk(h)] = { q: h[0], r: h[1], terrain: null, number: null };
    const byTerrain = {}, terrains = [];
    hexes.forEach((h, i) => {
      const [t, conf] = Object.entries(tileProbs[i]).reduce((a, b) => (b[1] > a[1] ? b : a));
      const known = t in TERRAIN_LIMITS;
      terrains.push(known ? t : null);
      out[hk(h)].terrain = known ? t : null;
      if (!known || conf < tileThreshold) flagged.add(hk(h));
      if (known) (byTerrain[t] = byTerrain[t] || []).push([conf, hk(h)]);
    });
    for (const [t, items] of Object.entries(byTerrain))  // havuzu aşanların en az emin olunanları sorulur
      items.sort((a, b) => a[0] - b[0]).slice(0, Math.max(0, items.length - TERRAIN_LIMITS[t])).forEach(([, k]) => flagged.add(k));
    const numbered = hexes.map((_, i) => i).filter(i => terrains[i] && terrains[i] !== "desert");
    const a = assignNumbers(numbered.map(i => tokenProbs[i]));
    const reds = [];
    numbered.forEach((i, k) => {
      const key = hk(hexes[i]);
      out[key].number = a.numbers[k];
      if (a.numbers[k] === null || a.margin[k] < TOKEN_MARGIN || a.prob[k] < TOKEN_FLOOR) flagged.add(key);
      if (a.numbers[k] === 6 || a.numbers[k] === 8) reds.push([a.margin[k], hexes[i]]);
    });
    for (let x = 0; x < reds.length; x++) for (let y = x + 1; y < reds.length; y++) {  // 6 ile 8 yan yana gelmez
      const [ma, ha] = reds[x], [mb, hb] = reds[y];
      if (DIRS.some(([dq, dr]) => hb[0] - ha[0] === dq && hb[1] - ha[1] === dr)) flagged.add(hk(ma <= mb ? ha : hb));
    }
    return { tiles: Object.values(out), flagged: [...flagged] };
  }

  // ---- tarayıcı: modeller bir kez yüklenir ----
  let models = null;
  async function load(base) {
    if (!models) models = (async () => {
      tflite.setWasmPath("https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/wasm/");
      const labels = await (await fetch(base + "labels.json")).json();
      const [tile, token] = await Promise.all(["tile", "token"].map(n => tflite.loadTFLiteModel(base + n + ".tflite")));
      return { labels, tile, token };
    })().catch(e => { models = null; throw e; });
    return models;
  }

  function classify(model, labels, crop, n) {
    const out = tf.tidy(() => model.predict(tf.tensor4d(crop, [1, n, n, 3])).dataSync());
    return Object.fromEntries(labels.map((l, i) => [l, out[i]]));
  }

  // img: ImageData; points: 4 köşe karonun görseldeki merkezi (anchors() sırasıyla).
  async function recognizeImage(img, points, base = "models/") {
    const H = homography(anchors().map(center), points);
    if (!H) throw new Error("The points are crossed or overlapping.");
    const m = await load(base), size = m.labels.token.size || 64;
    const hexes = [], tiles = [], tokens = [], outside = [];
    for (const h of LAND) {
      const t = sample(img, H, center(h), TILE_SPAN, TILE_CROP);
      if (!t) { outside.push(h); continue; }
      hexes.push(h);
      tiles.push(classify(m.tile, m.labels.tile.labels, t, TILE_CROP));
      let tok = sample(img, H, center(h), TOKEN_SPAN, size);
      const avg = {};
      for (let k = 0; k < 4; k++) {  // pul her yönde durabilir: 4 okumanın ortalaması
        for (const [l, p] of Object.entries(classify(m.token, m.labels.token.labels, tok, size))) avg[l] = (avg[l] || 0) + p / 4;
        tok = rotate(tok, size);
      }
      tokens.push(avg);
    }
    return decide(hexes, tiles, tokens, outside, m.labels.tile.threshold);
  }

  const api = { anchors, center, homography, hungarian, assignNumbers, decide, recognizeImage, load, LAND, NUMBERS };
  if (typeof module !== "undefined") module.exports = api; else root.Recognize = api;
})(this);
