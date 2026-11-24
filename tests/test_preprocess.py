import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

import preprocess as pp  # noqa: E402
from schema import LEAKY_COLS  # noqa: E402

SIM_SAMPLE = 400  # testte simülasyonun ilk 100 oyunu


class TestPreprocess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = pp.load_raw()
        sim = raw[raw["source"] == "sim"].head(SIM_SAMPLE)
        cls.raw = pd.concat([raw[raw["source"] == "human"], sim], ignore_index=True)
        cls.df, cls.report = pp.clean(cls.raw)
        cls.table = pp.make_table(cls.df)
        cls.parts = pp.split(cls.table)

    def test_clean_removes_unfinished(self):
        broken = self.raw.copy()
        broken.loc[broken["game_id"] == "s1", "finished"] = 0
        df, report = pp.clean(broken)
        self.assertNotIn("s1", set(df["game_id"]))
        self.assertEqual(report["bitmeyen oyun satırı"], 4)

    def test_mixed_split_puts_humans_everywhere_without_splitting_games(self):
        parts = pp.split(self.table, mixed=True)
        self.assertEqual(sum(len(p) for p in parts.values()), len(self.table))
        for p in parts.values():
            self.assertGreater((p["source"] == "human").sum(), 0)
        games = [set(p["game_id"]) for p in parts.values()]
        self.assertFalse(games[0] & games[1] or games[0] & games[2] or games[1] & games[2])

    def test_no_leak_in_features(self):
        for full in (False, True):
            self.assertFalse(set(pp.features_of(full)) & set(LEAKY_COLS))

    def test_split_groups_disjoint(self):
        ids = {k: set(v["game_id"]) for k, v in self.parts.items()}
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b:
                    self.assertFalse(ids[a] & ids[b], (a, b))
        self.assertTrue(all(g.startswith("h") for g in ids["human"]))
        self.assertTrue(all(g.startswith("s") for k in ("train", "val", "test") for g in ids[k]))

    def test_pipeline_fits_both_feature_sets(self):
        tr, hu = self.parts["train"], self.parts["human"]
        for full in (False, True):
            p = pp.pipeline(LogisticRegression(max_iter=500), full=full).fit(tr[pp.features_of(full)], tr["won"])
            proba = p.predict_proba(hu[pp.features_of(full)])[:, 1]  # insan verisinde harita sütunları boş
            self.assertFalse(np.isnan(proba).any())
            self.assertEqual(len(proba), 200)


if __name__ == "__main__":
    unittest.main()
