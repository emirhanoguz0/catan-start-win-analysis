// Kazanma tahmini tarayıcıda: harita -> 31 girdi -> olasılık. web/hexboard.py'nin birebir JavaScript eşi
// (o da Hexpert win_features.dart ve features.py + board_context.py ile birebir).
// Eşitlik testi: tests/test_pages.py (node ile, tests/fixtures/parity_games.json, 200 oyun).
// Harita: {tiles: [{q,r,terrain,number}], ports: [{q,r,side,kind}], placed: [{node: [[q,r]x3], player}]}.
(function (root) {
  const FAR = 7;
  const DIRS = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]];
  const CODES = ["L", "C", "W", "O", "S"];
  const TERRAIN_CODE = { forest: "L", hills: "C", fields: "W", mountains: "O", pasture: "S" };
  const CATAN_NAME = { L: "WOOD", C: "BRICK", W: "WHEAT", O: "ORE", S: "SHEEP" };
  const PORT_CODE = { wood: "L", brick: "C", grain: "W", ore: "O", wool: "S", any3: null };

  const pips = n => (n && n >= 2 && n <= 12 && n !== 7 ? 6 - Math.abs(7 - n) : 0);
  const hk = h => h[0] + "," + h[1];
  const neighbors = h => DIRS.map(([a, b]) => [h[0] + a, h[1] + b]);
  const nodeOf = hs => hs.map(h => [h[0], h[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const nk = n => n.map(hk).join("|");  // köşe anahtarı
  const unkey = k => k.split("|").map(s => s.split(",").map(Number));
  const nodesOfHex = h => { const n = neighbors(h); return [0, 1, 2, 3, 4, 5].map(i => nk(nodeOf([h, n[i], n[(i + 1) % 6]]))); };
  const sideNodes = (h, s) => { const n = nodesOfHex(h); return [n[(s + 5) % 6], n[s]]; };
  function adjacentNodes(k) {
    const [a, b, c] = unkey(k);
    const other = (x, y, not) => neighbors(x).find(h => hk(h) !== hk(not) && neighbors(y).some(m => hk(m) === hk(h)));
    return [nk(nodeOf([a, b, other(a, b, c)])), nk(nodeOf([a, c, other(a, c, b)])), nk(nodeOf([b, c, other(b, c, a)]))];
  }
  // Python demetlerinin sırası: sayılar sayısal, metinler sözlük sırasıyla, soldan sağa.
  const cmp = (x, y) => { for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return x[i] < y[i] ? -1 : 1; return 0; };
  const minBy = (xs, key) => xs.reduce((best, x) => (best === undefined || cmp(key(x), key(best)) < 0 ? x : best), undefined);

  class Ctx {
    constructor(tiles, ports) {
      this.tiles = tiles;  // Map "q,r" -> [terrain, number]
      this.landNodes = new Set();
      for (const [k, [t]] of tiles) if (t !== "sea") nodesOfHex(k.split(",").map(Number)).forEach(n => this.landNodes.add(n));
      this.portsAt = new Map(); this.portNodes = new Map();
      for (const p of ports) for (const n of sideNodes([p.q, p.r], p.side)) {
        const at = this.portsAt.get(n) || []; if (!at.includes(p.kind)) at.push(p.kind); this.portsAt.set(n, at);
        if (!this.portNodes.has(p.kind)) this.portNodes.set(p.kind, new Set());
        this.portNodes.get(p.kind).add(n);
      }
      this.boardPips = {};
      for (const [t, num] of tiles.values()) { const c = TERRAIN_CODE[t]; if (c) this.boardPips[c] = (this.boardPips[c] || 0) + pips(num); }
    }
    land(h) { const t = this.tiles.get(hk(h)); return !!t && t[0] !== "sea"; }
    landTiles(k) { return unkey(k).filter(h => this.land(h)).map(h => this.tiles.get(hk(h))); }
    production(k) {
      const out = {};
      for (const [t, num] of this.landTiles(k)) { const c = TERRAIN_CODE[t]; if (c) out[c] = (out[c] || 0) + pips(num); }
      return out;
    }
    nodePips(k) { return Object.values(this.production(k)).reduce((a, b) => a + b, 0); }
    distances(start, cutoff) {
      const out = new Map();
      for (const s of start) {
        const dist = new Map([[s, 0]]); let frontier = [s];
        for (let step = 1; step <= cutoff && frontier.length; step++) {
          const next = [];
          for (const n of frontier) for (const m of adjacentNodes(n)) {
            if (dist.has(m) || !(this.landNodes.has(n) && this.landNodes.has(m))) continue;
            dist.set(m, step); next.push(m);
          }
          frontier = next;
        }
        for (const [n, d] of dist) if (d < (out.has(n) ? out.get(n) : cutoff + 1)) out.set(n, d);
      }
      return out;
    }
  }

  function pairs(c, k) {
    const out = c.landTiles(k).map(([t, num]) => [num || 0, TERRAIN_CODE[t] || "D"]);
    for (const kind of c.portsAt.get(k) || []) if (out.length < 3) out.push([0, kind === "any3" ? "3G" : "2" + PORT_CODE[kind]]);
    while (out.length < 3) out.push([0, "B"]);
    return out.slice(0, 3);
  }

  function playerFeatures(c, homes) {
    const p = { L: 0, C: 0, W: 0, O: 0, S: 0 }, numbers = new Set(), ports = new Set();
    let n68 = 0, desert = 0, sea = 0;
    for (const k of homes) for (const [number, code] of pairs(c, k)) {
      if (code in p) { p[code] += pips(number); numbers.add(number); n68 += number === 6 || number === 8; }
      else if (code === "D") desert++;
      else if (code === "B") sea++;
      else ports.add(code);
    }
    const f = {};
    for (const r of CODES) f["pips_" + r] = p[r];
    const two = [...ports].filter(s => s[0] === "2");
    Object.assign(f, {
      pips_total: CODES.reduce((a, r) => a + p[r], 0),
      n_resources: CODES.filter(r => p[r] > 0).length,
      n_numbers: numbers.size, n_6_8: n68, desert_adjacent: desert, sea_adjacent: sea,
      port_3to1: +ports.has("3G"), port_2to1: +(two.length > 0), port_2to1_match: +two.some(s => p[s.slice(1)] > 0),
    });
    return f;
  }

  function context(c, mine, rivals, occupied) {
    const dist = c.distances(mine, FAR), d = n => (dist.has(n) ? dist.get(n) : FAR);
    const myPips = {};
    for (const n of mine) for (const [r, v] of Object.entries(c.production(n))) myPips[r] = (myPips[r] || 0) + v;
    const have = new Set(Object.keys(myPips).filter(r => myPips[r] > 0));
    const free = [...c.landNodes].filter(n => !occupied.has(n) && !adjacentNodes(n).some(m => occupied.has(m)));
    const exp = free.filter(n => d(n) <= 2);
    const newRes = new Set(exp.flatMap(n => Object.keys(c.production(n))).filter(r => !have.has(r)));
    const missing = exp.map(n => Object.entries(c.production(n)).filter(([r]) => !have.has(r)).reduce((a, [, v]) => a + v, 0));
    const portD = {};
    for (const [kind, ns] of c.portNodes) portD[kind] = Math.min(FAR, ...[...ns].map(d));
    const portDistOf = r => { const kind = r === null ? "any3" : Object.keys(PORT_CODE).find(k => PORT_CODE[k] === r); return kind in portD ? portD[kind] : FAR; };
    const strongest = minBy(Object.keys(myPips), r => [-myPips[r], portDistOf(r), CATAN_NAME[r]]);
    const near = minBy(Object.entries(portD).filter(([k]) => PORT_CODE[k]).map(([k, dd]) => [dd, -(myPips[PORT_CODE[k]] || 0), CATAN_NAME[PORT_CODE[k]], PORT_CODE[k]]), x => x);
    const nearR = near ? near[3] : null;
    const rivalD = c.distances(rivals, 2);
    const tilesOf = ns => new Set(ns.flatMap(n => unkey(n).filter(h => c.land(h)).map(hk)));
    const rivalTiles = tilesOf(rivals), myTiles = tilesOf(mine);
    let share = 0;
    for (const [r, v] of Object.entries(c.boardPips)) if (v) share = Math.max(share, (myPips[r] || 0) / v);
    let robber = 0;
    for (const h of myTiles) { const [t, num] = c.tiles.get(h); if (!rivalTiles.has(h) && TERRAIN_CODE[t]) robber += pips(num); }
    return {
      exp_spots: exp.length,
      exp_best_pips: Math.max(0, ...exp.map(n => c.nodePips(n))),
      exp_new_resources: newRes.size,
      exp_missing_pips: Math.max(0, ...missing),
      port_dist: Math.min(FAR, ...Object.values(portD)),
      port_match_dist: portDistOf(strongest === undefined ? null : strongest),
      port_match_pips: nearR ? myPips[nearR] || 0 : 0,
      rival_near: rivals.filter(n => d(n) <= 3).length,
      contested_spots: exp.filter(n => rivalD.has(n)).length,
      robber_risk: robber,
      resource_share: share,
    };
  }

  function winFeatures(req) {
    const tiles = new Map(req.tiles.map(t => [t.q + "," + t.r, [t.terrain, t.number == null ? null : t.number]]));
    const placed = req.placed.map(p => [nk(nodeOf(p.node)), p.player]);
    const homes = {};
    for (const [n, p] of placed) (homes[p] = homes[p] || []).push(n);
    const players = Object.keys(homes).map(Number).sort();
    if (players.length !== 4 || players.some(p => homes[p].length !== 2)) return null;
    const c = new Ctx(tiles, req.ports || []), occupied = new Set(placed.map(([n]) => n));
    const out = {}, totals = {};
    for (const p of players) { out[p] = playerFeatures(c, homes[p]); totals[p] = out[p].pips_total; }
    const total = players.reduce((a, p) => a + totals[p], 0);
    const bp = CODES.map(r => c.boardPips[r] || 0), mean = bp.reduce((a, b) => a + b, 0) / bp.length;
    const best = Math.max(0, ...[...c.landNodes].map(n => c.nodePips(n)));
    const red = [...tiles].filter(([, [t, n]]) => t !== "sea" && (n === 6 || n === 8)).map(([k]) => k);
    const redSet = new Set(red);
    const redAdj = red.some(k => neighbors(k.split(",").map(Number)).some(m => redSet.has(hk(m))));
    for (const me of players) {
      const f = out[me];
      f.pips_vs_others = totals[me] - (total - totals[me]) / 3;
      f.pips_rank = 1 + players.filter(p => totals[p] > totals[me]).length;
      let w = 0;
      CODES.forEach((r, i) => { if (bp[i] > 0) w += f["pips_" + r] * (mean / bp[i]); });
      f.pips_scarcity_weighted = w;
      f.board_best_spot = best;
      f.board_red_adjacent = redAdj ? 1 : 0;
      Object.assign(f, context(c, homes[me], players.filter(p => p !== me).flatMap(p => homes[p]), occupied));
      f.seat = me;
    }
    return out;
  }

  function probability(model, feats) {  // ağaç gezgini (hexboard.py probability ile aynı)
    const x = model.features.map(n => (n in feats ? feats[n] : NaN));
    let raw = model.baseline;
    for (const t of model.trees) {
      let i = 0;
      while (!t.leaf[i]) { const v = x[t.f[i]]; const left = Number.isNaN(v) ? t.m[i] : v <= t.t[i]; i = left ? t.l[i] : t.r[i]; }
      raw += t.v[i];
    }
    return 1 / (1 + Math.exp(-raw));
  }

  function predict(model, req) {  // 4 oyuncunun olasılığı ve payı (toplam 1'e ölçeklenir)
    const feats = winFeatures(req);
    if (!feats) return null;
    const ps = Object.keys(feats).map(Number).sort();
    const probs = ps.map(p => probability(model, feats[p])), total = probs.reduce((a, b) => a + b, 0);
    return ps.map((p, i) => ({ player: p, probability: probs[i], share: probs[i] / total, features: feats[p] }));
  }

  const api = { predict, winFeatures, probability };
  if (typeof module !== "undefined") module.exports = api; else root.Hexboard = api;
})(this);
