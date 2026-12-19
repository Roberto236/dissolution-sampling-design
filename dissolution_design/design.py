"""Local D-optimal designs for a fixed budget of extra observations."""

from itertools import combinations
from math import comb

import numpy as np

from .kinetics import OBS_SD, SCALE, jacobian


def information(times, nominal, vessels=4):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("times must be a vector of finite, nonnegative values")
    if vessels < 1 or int(vessels) != vessels:
        raise ValueError("vessels must be a positive integer")
    derivatives = jacobian(times, nominal) * SCALE / OBS_SD
    return vessels * derivatives.T @ derivatives


def log_volume(info):
    if np.linalg.matrix_rank(info) < len(info):
        return -np.inf
    sign, log_determinant = np.linalg.slogdet(info)
    return float(log_determinant) if sign > 0 else -np.inf


def add_times(baseline, candidates, nominal, budget=4, vessels=4, *, method="greedy"):
    """Return the extra sample times and the information matrix for the full schedule."""
    available = sorted(set(map(float, candidates)) - set(map(float, baseline)))
    if not 0 <= budget <= len(available):
        raise ValueError("budget must fit the number of unused candidate times")
    base = information(baseline, nominal, vessels)
    contributions = {t: information([t], nominal, vessels) for t in available}
    if method == "exact":
        if comb(len(available), budget) > 100_000:
            raise ValueError("exact search exceeds 100,000 schedules; use greedy selection")

        def matrix(schedule):
            return sum((contributions[t] for t in schedule), base)

        chosen = max(combinations(available, budget), key=lambda s: log_volume(matrix(s)))
        return list(chosen), matrix(chosen)
    if method != "greedy":
        raise ValueError("unknown design method")
    chosen = []
    for _ in range(budget):
        pick = max(available, key=lambda t: log_volume(base + contributions[t]))
        base = base + contributions[pick]
        chosen.append(pick)
        available.remove(pick)
    return chosen, base
