import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import board_context as bc  # noqa: E402


@unittest.skipUnless(os.environ.get("PYTHONHASHSEED") == "0", "PYTHONHASHSEED=0 gerekir (bot küme sırası)")
class TestBoardContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game, cls.m, cls.homes = bc.setup(1)

    def test_replay_matches_simulation(self):
        rows = bc.game_rows(1)  # games.csv'de s1, 1. koltuk bu yerleşimle kayıtlı
        self.assertEqual(rows[0]["_check"], "6W|5S|9O|3C|8L|4L")

    def test_ranges(self):
        for r in bc.game_rows(1):
            self.assertTrue(0 <= r["resource_share"] <= 1)
            self.assertTrue(0 <= r["port_dist"] <= bc.FAR)
            self.assertLessEqual(r["contested_spots"], r["exp_spots"])
            self.assertLessEqual(r["rival_near"], 6)

    def test_settlement_on_port_has_distance_zero(self):
        port_node = min(n for nodes in self.m.port_nodes.values() for n in nodes)
        ctx = bc.player_context(self.game.state.board, self.m, [port_node], [])
        self.assertEqual(ctx["port_dist"], 0)
        self.assertEqual(ctx["rival_near"], 0)
        self.assertEqual(ctx["contested_spots"], 0)


if __name__ == "__main__":
    unittest.main()
