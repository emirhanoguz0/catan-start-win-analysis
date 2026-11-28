"""docs/ (GitHub Pages) JavaScript'i: tarayıcıdaki tahmin Python hattıyla birebir mi, tanımanın saf kısımları doğru mu.
node gerekir; yoksa atlanır."""

import json
import os
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
NODE = shutil.which("node")

SCRIPT = r"""
const hb = require(process.argv[1] + "/hexboard.js"), rec = require(process.argv[1] + "/recognize.js");
const model = require(process.argv[1] + "/app_model.json"), games = require(process.argv[2]);
const out = { worstF: 0, worstP: 0 };
for (const g of games) hb.predict(model, g).forEach((p, i) => {
  const e = g.expected[i];
  for (const [k, v] of Object.entries(e.features)) out.worstF = Math.max(out.worstF, Math.abs(v - p.features[k]));
  out.worstP = Math.max(out.worstP, Math.abs(e.proba - p.probability));
});
// Macar yöntemi: rastgele matrislerde kaba kuvvetle aynı maliyet
let seed = 1; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const perms = n => n ? perms(n - 1).flatMap(p => [...Array(n).keys()].map(i => [...p.slice(0, i), n - 1, ...p.slice(i)])) : [[]];
out.hungarianOk = true;
for (let t = 0; t < 30; t++) {
  const n = 1 + Math.floor(rnd() * 6), c = [...Array(n)].map(() => [...Array(n)].map(rnd));
  const a = rec.hungarian(c), cost = p => p.reduce((s, j, i) => s + c[i][j], 0);
  if (Math.abs(cost(a) - Math.min(...perms(n).map(cost))) > 1e-9) out.hungarianOk = false;
}
// karar: 18 karo kendi sayısını güçlü okur, ikisi 6/8 arasında kararsız -> yalnız onlar sorulur
const truth = {}; const nums = [5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11];
const terr = ["mountains", "pasture", "forest", "fields", "hills", "pasture", "hills", "fields", "forest", "desert",
  "forest", "mountains", "forest", "mountains", "fields", "pasture", "hills", "fields", "pasture"];
let k = 0;
const hexes = rec.LAND, tileP = [], tokP = [];
hexes.forEach((h, i) => {
  tileP.push({ [terr[i]]: 0.95, sea: 0.05 });
  const n = terr[i] === "desert" ? null : nums[k++];
  truth[h.join(",")] = [terr[i], n];
  tokP.push(n ? { [String(n)]: 0.99, none: 0.01 } : { none: 0.99 });
});
const amb = hexes.findIndex(h => truth[h.join(",")][1] === 6), amb2 = hexes.findIndex(h => truth[h.join(",")][1] === 8);
tokP[amb] = { "6": 0.5, "8": 0.5 }; tokP[amb2] = { "6": 0.5, "8": 0.5 };
const r = rec.decide(hexes, tileP, tokP, [], 0.5);
out.tilesOk = r.tiles.every(t => truth[t.q + "," + t.r][0] === t.terrain && (truth[t.q + "," + t.r][1] === t.number || [amb, amb2].map(i => hexes[i].join(",")).includes(t.q + "," + t.r)));
out.flagged = r.flagged.sort();
out.expectFlag = [amb, amb2].map(i => hexes[i].join(",")).sort();
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(NODE, "node yok")
class PagesTest(unittest.TestCase):
    def test_js_matches_python_and_recognition_logic(self):
        games = os.path.join(ROOT, "tests", "fixtures", "parity_games.json")
        res = subprocess.run([NODE, "-e", SCRIPT, DOCS, games], capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res.returncode, 0, res.stderr)
        out = json.loads(res.stdout)
        self.assertEqual(out["worstF"], 0, "özellikler birebir")
        self.assertLess(out["worstP"], 1e-12)
        self.assertTrue(out["hungarianOk"])
        self.assertTrue(out["tilesOk"])
        self.assertEqual(out["flagged"], out["expectFlag"])

    def test_site_files_present(self):
        for f in ["index.html", "hexboard.js", "recognize.js", "app_model.json",
                  "models/tile.tflite", "models/token.tflite", "models/labels.json"]:
            self.assertTrue(os.path.exists(os.path.join(DOCS, f)), f)
        html = open(os.path.join(DOCS, "index.html"), encoding="utf-8").read()
        self.assertNotIn("/api/", html, "site sunucusuz çalışmalı")


if __name__ == "__main__":
    unittest.main()
