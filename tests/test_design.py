import unittest

import numpy as np

from dissolution_design.design import add_times, information, log_volume
from dissolution_design.kinetics import EARLY_TIMES, TRUTH


class SearchChecks(unittest.TestCase):
    def test_exact_dominates_greedy(self):
        candidates = [2, 15, 25, 35, 40, 75, 120, 120, 150]
        _, greedy = add_times(EARLY_TIMES, candidates, TRUTH)
        extra, best = add_times(EARLY_TIMES, candidates, TRUTH, method="exact")
        np.testing.assert_allclose(best, information(np.r_[EARLY_TIMES, extra], TRUTH))
        self.assertGreaterEqual(log_volume(best) + 1e-10, log_volume(greedy))
        self.assertEqual(len(set(extra)), 4)
        self.assertNotIn(2, extra)

    def test_rank_deficiency(self):
        self.assertEqual(log_volume(information([10, 10, 10], TRUTH)), -np.inf)

    def test_bad_candidates(self):
        with self.assertRaises(ValueError):
            add_times(EARLY_TIMES, [-5, 50], TRUTH, 1)
        with self.assertRaisesRegex(ValueError, "100,000"):
            add_times(EARLY_TIMES, range(120), TRUTH, method="exact")
