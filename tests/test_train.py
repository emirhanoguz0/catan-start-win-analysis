import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import train_models as tm  # noqa: E402


class TestTrainHelpers(unittest.TestCase):
    def test_game_top1(self):
        df = pd.DataFrame({"game_id": ["a"] * 4 + ["b"] * 4, "won": [0, 1, 0, 0, 1, 0, 0, 0]})
        score = np.array([.1, .9, .2, .3, .1, .8, .2, .3])  # a: doğru, b: yanlış
        self.assertEqual(tm.game_top1(df, score), 0.5)

    def test_threshold_and_metrics(self):
        df = pd.DataFrame({"game_id": ["a"] * 4, "won": [0, 1, 0, 0]})
        score = np.array([.2, .9, .4, .1])
        th = tm.best_threshold(df.won, score)
        m = tm.metrics(df, score, th)
        self.assertEqual((m["F1"], m["özgüllük"], m["ROC-AUC"]), (1.0, 1.0, 1.0))
        self.assertEqual(m["karmaşıklık"], [[3, 0], [0, 1]])


if __name__ == "__main__":
    unittest.main()
