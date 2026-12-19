"""Nominal local D-design with the same number of added draws per vessel."""

import numpy as np

from kinetics import OBS_SD, SCALE, jacobian


def information(times, nominal, vessels=4):
    derivatives = jacobian(np.asarray(times, dtype=float), nominal) * SCALE / OBS_SD
    return vessels * derivatives.T @ derivatives


def log_volume(info):
    sign, log_determinant = np.linalg.slogdet(info)
    return float(log_determinant) if sign > 0 else -np.inf


def add_times(baseline, candidates, nominal, budget=4, vessels=4):
    available = sorted(set(map(float, candidates)) - set(map(float, baseline)))
    if not 0 <= budget <= len(available):
        raise ValueError("budget must fit the number of unused candidate times")
    base = information(baseline, nominal, vessels)
    contributions = {t: information([t], nominal, vessels) for t in available}
    chosen = []
    for _ in range(budget):
        pick = max(available, key=lambda t: log_volume(base + contributions[t]))
        base = base + contributions[pick]
        chosen.append(pick)
        available.remove(pick)
    return chosen, base
