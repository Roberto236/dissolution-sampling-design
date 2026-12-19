import unittest

import numpy as np

from dissolution_design.design import add_times, information, log_volume
from dissolution_design.inference import confidence_components, fit_curve
from dissolution_design.kinetics import EARLY_TIMES, OBS_SD, TRUTH, jacobian, release


class DesignChecks(unittest.TestCase):
    def test_derivative_matches_centered_difference(self):
        times = np.array([1.0, 5.0, 20.0, 120.0])
        offsets = np.eye(4) * 1e-6
        numeric = np.column_stack(
            [(release(times, TRUTH + d) - release(times, TRUTH - d)) / 2e-6 for d in offsets]
        )
        np.testing.assert_allclose(jacobian(times, TRUTH), numeric, rtol=2e-6, atol=1e-7)

    def test_noiseless_curve_recovers_parameters(self):
        times = np.r_[EARLY_TIMES, 15, 30, 65, 120]
        result = fit_curve(times, release(times, TRUTH), np.full(times.size, OBS_SD))
        np.testing.assert_allclose(result.theta, TRUTH, rtol=1e-6)

    def test_design_adds_distinct_observations(self):
        chosen, result = add_times(EARLY_TIMES, [2, 5, 11, 24, 80, 120, 120], TRUTH, 3)
        self.assertEqual(len(set(chosen)), 3)
        self.assertFalse(set(chosen).intersection(EARLY_TIMES))
        np.testing.assert_allclose(result, information(np.r_[EARLY_TIMES, chosen], TRUTH))
        self.assertGreater(log_volume(result), log_volume(information(EARLY_TIMES, TRUTH)))

    def test_disconnected_profile(self):
        self.assertEqual(
            confidence_components(np.arange(5), [0, 0, 2, 0, 2], 1), [(0.0, 1.5), (2.5, 3.5)]
        )


if __name__ == "__main__":
    unittest.main()
