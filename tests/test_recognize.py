import base64
import itertools
import os
import random
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from web import recognize as rec  # noqa: E402

HEXPERT = os.path.join(os.path.dirname(ROOT), "Hexpert")
BOARD = os.path.join(HEXPERT, "reference", "rulebook", "base-map-zoom.jpg")
TILE_LABELS = ["forest", "hills", "pasture", "fields", "mountains", "desert", "sea", "gold", "fog"]
TOKEN_LABELS = ["none", "2", "3", "4", "5", "6", "8", "9", "10", "11", "12"]


class PureTest(unittest.TestCase):
    def test_hungarian_matches_brute_force(self):
        rng = random.Random(1)
        for _ in range(30):
            n = rng.randint(1, 6)
            c = [[rng.random() for _ in range(n)] for _ in range(n)]
            a = rec.hungarian(c)
            best = min(sum(c[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
            self.assertAlmostEqual(sum(c[i][a[i]] for i in range(n)), best)

    def test_homography_maps_anchors(self):
        src = [rec.center(a) for a in rec.anchors()]
        dst = [(100, 120), (900, 80), (950, 700), (60, 760)]
        h = rec.homography(src, dst)
        for (x, y), (u, v) in zip(src, dst):
            p = h @ [x, y, 1]
            self.assertAlmostEqual(p[0] / p[2], u, places=6)
            self.assertAlmostEqual(p[1] / p[2], v, places=6)
        self.assertIsNone(rec.homography(src, [dst[0], dst[2], dst[1], dst[3]]), "çapraz işaret")

    def test_assignment_respects_counts_and_flags_ties(self):
        # 18 karo kendi sayısını güçlü okur; iki karo 6 ile 8 arasında kararsız
        probs = [{str(n): 0.9, "none": 0.01} for n in rec.NUMBERS]
        probs[7] = {"6": 0.5, "8": 0.5}
        probs[9] = {"6": 0.5, "8": 0.5}
        numbers, margin, _ = rec.assign_numbers(probs)
        self.assertEqual(sorted(numbers), rec.NUMBERS)
        self.assertLess(margin[7], rec.TOKEN_MARGIN)
        self.assertGreater(margin[0], rec.TOKEN_MARGIN)

    def test_recognize_with_stub_models(self):
        """Kesim renginden karo, sayı listesinden pul okuyan sahte modellerle uçtan uca."""
        img = np.zeros((800, 800, 3), np.uint8)
        pts = [(250, 150), (550, 150), (550, 650), (250, 650)]
        terrains = ["forest"] * 4 + ["hills"] * 3 + ["pasture"] * 4 + ["fields"] * 4 + ["mountains"] * 3 + ["desert"]
        rng = random.Random(0)
        while True:  # 6 ile 8 yan yana gelmesin (gelirse kural gereği sorulur)
            nums = iter(rng.sample(rec.NUMBERS, 18))
            truth = {h: (t, None if t == "desert" else next(nums)) for h, t in zip(rec.LAND, terrains)}
            red = {h for h, (_, n) in truth.items() if n in (6, 8)}
            if not any((h[0] + a, h[1] + b) in red for h in red for a, b in rec.DIRS):
                break
        order = [h for h in rec.LAND]

        def tile_model(batch):
            out = np.full((len(batch), len(TILE_LABELS)), 0.01)
            for i, h in enumerate(order[:len(batch)]):
                out[i, TILE_LABELS.index(truth[h][0])] = 0.95
            return out

        def token_model(batch):
            n = len(batch) // 4
            out = np.full((len(batch), len(TOKEN_LABELS)), 0.001)
            for k in range(4):
                for i, h in enumerate(order[:n]):
                    out[k * n + i, TOKEN_LABELS.index(str(truth[h][1]) if truth[h][1] else "none")] = 0.99
            return out

        res = rec.recognize(img, pts, tile_model, token_model, TILE_LABELS, TOKEN_LABELS, 0.5, 32)
        got = {(t["q"], t["r"]): (t["terrain"], t["number"]) for t in res["tiles"]}
        self.assertEqual(got, truth)
        self.assertEqual(res["flagged"], [])

    def test_bad_anchors_raise(self):
        with self.assertRaises(ValueError):
            rec.recognize(np.zeros((10, 10, 3), np.uint8), [(0, 0)] * 4, None, None, [], [], 0.5, 32)


@unittest.skipUnless(os.path.exists(BOARD) and os.path.exists(os.path.join(HEXPERT, "training", ".venv")),
                     "Hexpert ortamı ya da kural kitabı görseli yok")
class LiveTest(unittest.TestCase):
    def test_rulebook_board(self):
        """Gerçek modeller (Hexpert eğitim ortamı, ~20 sn): kural kitabı başlangıç haritası birebir okunur."""
        from fastapi.testclient import TestClient
        from web.app import app
        k = 1.0  # görsel 1634 px genişlik; köşe karo merkezleri elle ölçüldü
        anchors = [[525 * k, 343 * k], [1008 * k, 343 * k], [1008 * k, 1180 * k], [525 * k, 1180 * k]]
        with TestClient(app) as client:
            image = base64.b64encode(open(BOARD, "rb").read()).decode()
            res = client.post("/api/tani", json={"image": image, "anchors": anchors})
            self.assertEqual(res.status_code, 200, res.text)
            got = {(t["q"], t["r"]): (t["terrain"], t["number"]) for t in res.json()["tiles"]}
            self.assertEqual(got[(0, -2)], ("mountains", 10))
            self.assertEqual(got[(0, 0)], ("desert", None))
            self.assertEqual(got[(-1, 2)], ("fields", 6))
            self.assertEqual(client.post("/api/tani", json={"image": image}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
