"""python -m unittest discover tests   (proje kökünden)"""

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import pandas as pd  # noqa: E402

from features import build_features, player_features  # noqa: E402
from parse_lumin import load_lumin, load_lumin_full  # noqa: E402
from schema import COLUMNS, SETTLEMENT_COLS  # noqa: E402

LUMIN = os.path.join(ROOT, "data", "raw", "lumin", "catanstats.csv")
needs_lumin = unittest.skipUnless(os.path.exists(LUMIN), "Kaggle Lumin verisi yok (data/raw/lumin, bkz. README)")


@needs_lumin
class TestLumin(unittest.TestCase):
    def test_shape_and_types(self):
        df = load_lumin(LUMIN)
        self.assertEqual(list(df.columns), COLUMNS)
        self.assertEqual(len(df), 200)
        self.assertEqual(df["game_id"].nunique(), 50)
        self.assertTrue((df.groupby("game_id")["won"].sum() == 1).all(), "her oyunda tek kazanan")
        self.assertEqual(df["s1_n1"].dtype.kind, "i")

    def test_first_row(self):
        r = load_lumin(LUMIN).iloc[0]
        self.assertEqual([(r["s1_n1"], r["s1_r1"]), (r["s1_n2"], r["s1_r2"]), (r["s1_n3"], r["s1_r3"])],
                         [(6, "L"), (3, "C"), (11, "C")])

    def test_dice_in_common_schema(self):
        df = load_lumin(LUMIN)
        self.assertEqual(df.loc[0, [f"dice_{n}" for n in range(2, 13)]].tolist(), [1, 3, 5, 8, 7, 10, 6, 7, 3, 4, 1])

    def test_full_me_filled(self):
        full = load_lumin_full(LUMIN)
        self.assertEqual(full["me"].sum(), 50)
        self.assertEqual(full["production"].iloc[0], 38)


@needs_lumin
class TestFeatures(unittest.TestCase):
    def test_game1_player1(self):
        f = player_features(load_lumin(LUMIN).iloc[0])
        # (6,L)5 (3,C)2 (11,C)2 | (9,L)4 (10,W)3 (11,O)2
        self.assertEqual((f["pips_L"], f["pips_C"], f["pips_W"], f["pips_O"], f["pips_S"]), (9, 4, 3, 2, 0))
        self.assertEqual(f["pips_total"], 18)
        self.assertEqual(f["n_resources"], 4)
        self.assertEqual(f["n_6_8"], 1)

    def test_ports_and_sea(self):
        row = {f"s{s}_{k}{i}": v for s in (1, 2) for i, (n, c) in enumerate(
            [(8, "O"), (0, "2O"), (0, "B")] if s == 1 else [(5, "W"), (0, "3G"), (0, "D")], 1)
            for k, v in (("n", n), ("r", c))}
        f = player_features(row)
        self.assertEqual((f["port_2to1_match"], f["port_3to1"], f["sea_adjacent"], f["desert_adjacent"]), (1, 1, 1, 1))

    def test_relative_features(self):
        out = build_features(load_lumin(LUMIN))
        self.assertTrue(out.groupby("game_id")["pips_rank"].min().eq(1).all())
        self.assertAlmostEqual(out.groupby("game_id")["pips_vs_others"].sum().abs().max(), 0, delta=1e-9)


@needs_lumin
class TestSimulation(unittest.TestCase):
    def test_three_games(self):
        import simulate
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "g.csv")
            simulate.main(["--games", "3", "--out", path])
            df = pd.read_csv(path)
            self.assertEqual(list(df.columns), COLUMNS)
            self.assertEqual(len(df), 12)
            for _, g in df[df["finished"] == 1].groupby("game_id"):
                self.assertEqual(g["won"].sum(), 1)
            codes = set(df[[c for c in SETTLEMENT_COLS if "_r" in c]].stack())
            self.assertTrue(codes <= {"L", "C", "W", "O", "S", "D", "B", "3G", "2L", "2C", "2W", "2O", "2S"})
            dice = df[[f"dice_{n}" for n in range(2, 13)]]
            self.assertTrue((dice.groupby(df["game_id"]).nunique() == 1).all().all(), "zarlar oyun başına aynı")
            self.assertTrue((dice.sum(axis=1) > 20).all())
            settled = df["end_settlements"] + df["end_cities"]
            self.assertTrue((settled >= 2).all() and (df["end_roads"] >= 2).all())
            self.assertTrue((df.groupby("game_id")["end_largest_army"].sum() <= 1).all())
            simulate.main(["--games", "3", "--out", path])  # kaldığı yerden: yeni satır yok
            self.assertEqual(len(pd.read_csv(path)), 12)
            # süreç yazarken ölmüş gibi: son oyunun 2 satırını sil, yarım bir satır ekle
            lines = open(path, encoding="utf-8").read().splitlines()
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write("\n".join(lines[:-2]) + "\nsim,s9,1,")
            simulate.main(["--games", "3", "--out", path])
            again = pd.read_csv(path)
            self.assertEqual(len(again), 12)
            self.assertEqual(sorted(again["game_id"].unique()), ["s1", "s2", "s3"])
            self.assertTrue((again.groupby("game_id").size() == 4).all())
            feats = build_features(df)
            self.assertFalse(feats["pips_scarcity_weighted"].isna().any())
            human = build_features(pd.concat([df, load_lumin(LUMIN)], ignore_index=True))
            self.assertTrue(human.loc[human["source"] == "human", "pips_scarcity_weighted"].isna().all())


class TestMaps(unittest.TestCase):
    def test_modes_and_rules(self):
        import simulate
        modes = {}
        for g in range(1, 301):
            mode, seed, m = simulate.build_map(g)
            modes[mode] = modes.get(mode, 0) + 1
            if mode in ("official", "red_rule"):
                self.assertFalse(simulate.red_adjacent(m), (g, mode))
            self.assertEqual(simulate.build_map(g)[1], seed, "aynı oyun aynı harita")
        self.assertEqual(set(modes), {"random", "official", "red_rule"})
        self.assertTrue(30 <= modes["random"] <= 90 and 90 <= modes["official"] <= 150, modes)


if __name__ == "__main__":
    unittest.main()
