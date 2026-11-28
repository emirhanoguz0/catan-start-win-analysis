import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient  # noqa: E402

from web import hexboard as hb  # noqa: E402
from web.app import app  # noqa: E402

with open(os.path.join(ROOT, "tests", "fixtures", "parity_games.json"), encoding="utf-8") as fh:
    GAMES = json.load(fh)


class WebTest(unittest.TestCase):
    def test_parity_with_pipeline(self):
        """Web özellikleri ve olasılıkları = Python hattı (200 test oyunu)."""
        model = hb.load_model()
        for g in GAMES:
            out = hb.predict(model, g)
            for exp, got in zip(g["expected"], out):
                self.assertEqual(exp["seat"], got["player"])
                for k, v in exp["features"].items():
                    self.assertAlmostEqual(v, got["features"][k], places=9, msg=k)
                self.assertAlmostEqual(exp["proba"], got["probability"], places=9)
            self.assertAlmostEqual(sum(p["share"] for p in out), 1.0)

    def test_api(self):
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/app_model.json").status_code, 200)
        g = {k: GAMES[0][k] for k in ("tiles", "ports", "placed")}
        res = client.post("/api/tahmin", json=g)
        self.assertEqual(res.status_code, 200)
        self.assertEqual([p["player"] for p in res.json()["players"]], [1, 2, 3, 4])

    def test_api_rejects_bad_boards(self):
        client = TestClient(app)
        g = {k: GAMES[0][k] for k in ("tiles", "ports", "placed")}
        cases = {
            "7 köy": {**g, "placed": g["placed"][:7]},
            "yan yana": {**g, "placed": g["placed"][:7] + [{"node": hb.adjacent_nodes(hb.node_key(g["placed"][0]["node"]))[0], "player": 4}]},
            "sayısız karo": {**g, "tiles": [{**t, "number": None} if t["terrain"] == "forest" else t for t in g["tiles"]]},
            "bozuk": {"tiles": "x"},
        }
        for name, req in cases.items():
            res = client.post("/api/tahmin", json=req)
            self.assertEqual(res.status_code, 422, name)
            self.assertIsInstance(res.json()["detail"], str, name)


if __name__ == "__main__":
    unittest.main()
