from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2

from .kinetics import LOWER, SCALE, UPPER, jacobian, release


@dataclass(frozen=True)
class Fit:
    theta: np.ndarray
    rss: float


STARTS = np.array(
    [
        [0.85, 0.30, 0.02, 0.17],
        [0.65, 0.55, 0.03, 0.07],
        [0.95, 0.75, 0.005, 0.30],
        [0.55, 0.15, 0.07, 0.50],
    ]
)


def fit_curve(time, observed, sigma, fixed_plateau=None, initial=None):
    free = np.arange(4) if fixed_plateau is None else np.arange(1, 4)
    if fixed_plateau is not None and not LOWER[0] <= fixed_plateau <= UPPER[0]:
        raise ValueError("fixed_plateau is outside the fitted bounds")

    def full(values):
        if fixed_plateau is None:
            return values
        return np.r_[fixed_plateau, values]

    def residual(values):
        return (release(time, full(values)) - observed) / sigma

    def gradient(values):
        return jacobian(time, full(values))[:, free] / sigma[:, None]

    starts = STARTS if initial is None else np.vstack((initial, STARTS))
    runs = []
    for start in starts:
        result = least_squares(
            residual,
            start[free],
            jac=gradient,
            bounds=(LOWER[free], UPPER[free]),
            x_scale=SCALE[free],
            max_nfev=800,
            ftol=1e-10,
            xtol=1e-10,
        )
        if result.success:
            runs.append(result)
    if not runs:
        raise RuntimeError("All optimizer starts failed")
    best = min(runs, key=lambda result: result.cost)
    return Fit(full(best.x), 2 * float(best.cost))


def profile_plateau(time, observed, sigma, fitted, points=81):
    grid = np.unique(np.r_[np.linspace(LOWER[0], UPPER[0], points), fitted.theta[0]])
    fits = [fit_curve(time, observed, sigma, plateau, fitted.theta) for plateau in grid]
    threshold = float(chi2.ppf(0.95, 1))
    return grid, np.maximum(0, np.array([row.rss for row in fits]) - fitted.rss), threshold


def confidence_components(grid, delta, threshold):
    """Approximate each connected accepted interval by linear interpolation."""
    components = []
    start = float(grid[0]) if delta[0] <= threshold else None
    for left in range(len(grid) - 1):
        right = left + 1
        left_inside = delta[left] <= threshold
        right_inside = delta[right] <= threshold
        if left_inside == right_inside:
            continue
        weight = (threshold - delta[left]) / (delta[right] - delta[left])
        crossing = float(grid[left] + weight * (grid[right] - grid[left]))
        if right_inside:
            start = crossing
        else:
            components.append((start, crossing))
            start = None
    if start is not None:
        components.append((start, float(grid[-1])))
    return components


def local_diagnostics(time, sigma, theta):
    weighted = jacobian(time, theta) * SCALE / sigma[:, None]
    _, singular, directions = np.linalg.svd(weighted, full_matrices=False)
    return singular, directions[-1]


def bootstrap(time, sigma, fitted, repeats, seed):
    rng = np.random.default_rng(seed)
    prediction = release(time, fitted.theta)
    samples = []
    failures = 0
    for _ in range(repeats):
        replicate = prediction + rng.normal(scale=sigma)
        try:
            samples.append(fit_curve(time, replicate, sigma, initial=fitted.theta).theta)
        except RuntimeError:
            failures += 1
    return np.asarray(samples).reshape(-1, len(fitted.theta)), failures
