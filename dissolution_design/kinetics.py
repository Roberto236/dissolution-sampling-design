"""Two-pool release model with a positive gap between the two rates."""

import numpy as np

NAMES = ("plateau", "fast_fraction", "slow_per_min", "rate_gap_per_min")
LOWER = np.array([0.05, 0.02, 0.0005, 0.001])
UPPER = np.array([1.00, 0.98, 0.35, 1.50])
SCALE = np.array([0.25, 0.30, 0.025, 0.15])
TRUTH = np.array([0.91, 0.33, 0.024, 0.16])
OBS_SD = 0.018
EARLY_TIMES = np.array([1, 2, 3, 5, 7, 10], dtype=float)


def release(time, theta):
    plateau, fraction, slow, gap = theta
    slow_release = -np.expm1(-slow * time)
    fast_release = -np.expm1(-(slow + gap) * time)
    return plateau * ((1 - fraction) * slow_release + fraction * fast_release)


def jacobian(time, theta):
    plateau, fraction, slow, gap = theta
    slow_left = np.exp(-slow * time)
    fast_left = np.exp(-(slow + gap) * time)
    remaining = (1 - fraction) * slow_left + fraction * fast_left
    return np.column_stack(
        [
            1 - remaining,
            plateau * (slow_left - fast_left),
            plateau * time * remaining,
            plateau * fraction * time * fast_left,
        ]
    )
