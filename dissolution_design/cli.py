import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .design import add_times, information, log_volume
from .inference import (
    bootstrap,
    confidence_components,
    fit_curve,
    local_diagnostics,
    profile_plateau,
)
from .kinetics import NAMES, OBS_SD, TRUTH, release


def load_trials(path):
    cases = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            cases.setdefault(row["trial"], []).append(
                [
                    float(row["minutes"]),
                    float(row["released_fraction"]),
                    float(row["assay_sd"]),
                ]
            )
    if set(cases) != {"early", "extended"}:
        raise ValueError("expected early and extended trials")
    result = {}
    for name, rows in cases.items():
        values = np.asarray(rows).T
        if values.shape[1] < 4 or not np.isfinite(values).all() or np.any(values[2] <= 0):
            raise ValueError(f"{name}: invalid times, observations, or assay SDs")
        result[name] = values
    return result


def run(path, output, repeats, profile_points):
    output.mkdir(parents=True, exist_ok=True)
    trials = load_trials(path)
    grid = np.linspace(0, 150, 301)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    fig_profile, ax_profile = plt.subplots(figsize=(7, 4), layout="constrained")
    summaries = {}
    cutoff = None
    for index, name in enumerate(("early", "extended")):
        time, observed, sigma = trials[name]
        fitted = fit_curve(time, observed, sigma)
        plateau, delta, cutoff = profile_plateau(time, observed, sigma, fitted, profile_points)
        singular, weakest = local_diagnostics(time, sigma, fitted.theta)
        samples, failures = bootstrap(time, sigma, fitted, repeats, seed=2017 + index)
        components = confidence_components(plateau, delta, cutoff)
        np.savetxt(
            output / f"{name}_profile.csv",
            np.column_stack((plateau, delta)),
            delimiter=",",
            header="plateau,delta_chi_square",
            comments="",
        )
        if len(samples):
            np.savetxt(
                output / f"{name}_bootstrap.csv",
                samples,
                delimiter=",",
                header=",".join(NAMES),
                comments="",
            )
        summaries[name] = {
            "estimate": dict(zip(NAMES, fitted.theta.tolist())),
            "weighted_rss": fitted.rss,
            "singular_values": singular.tolist(),
            "weakest_scaled_direction": dict(zip(NAMES, weakest.tolist())),
            "plateau_95pct_profile_components": components,
            "bootstrap_failures": failures,
        }
        axes[index].scatter(time, observed, s=15, alpha=0.6, label="Vessel readings")
        axes[index].plot(grid, release(grid, TRUTH), "--", color="0.45", label="Generating curve")
        axes[index].plot(grid, release(grid, fitted.theta), label="Fit")
        if len(samples) >= 10:
            bands = np.quantile([release(grid, theta) for theta in samples], [0.025, 0.975], axis=0)
            axes[index].fill_between(grid, *bands, alpha=0.18, label="Bootstrap curve band")
        axes[index].set(title=name.capitalize(), xlabel="Minutes", ylabel="Fraction released")
        axes[index].legend(fontsize=8)
        ax_profile.plot(plateau, delta, label=name.capitalize())

    ax_profile.axhline(cutoff, color="0.4", ls="--", label="Nominal 95% cutoff")
    ax_profile.set(xlabel="Plateau", ylabel="Increase in weighted RSS", ylim=(0, 16))
    ax_profile.legend()
    fig.savefig(output / "curves.png", dpi=145)
    fig_profile.savefig(output / "plateau_profile.png", dpi=145)
    plt.close("all")

    # Design from the early observations alone, before extra times are observed.
    candidates = [4, 6, 8, 12, 15, 20, 25, 30, 40, 55, 75, 100, 125, 150]
    nominal = np.array([summaries["early"]["estimate"][name] for name in NAMES])
    times, _, sigma = trials["early"]
    baseline, counts = np.unique(times, return_counts=True)
    if not np.all(counts == counts[0]) or not np.allclose(sigma, OBS_SD):
        raise ValueError("design comparison needs balanced repeats and the example measurement SD")
    vessels = int(counts[0])
    chosen, optimized = add_times(baseline, candidates, nominal, vessels=vessels)
    exact, best = add_times(baseline, candidates, nominal, vessels=vessels, method="exact")
    reference = [12, 25, 55, 100]
    scheduled = information(np.r_[baseline, reference], nominal, vessels)
    summaries["design"] = {
        "nominal_source": "early fit",
        "nominal_parameters": dict(zip(NAMES, nominal.tolist())),
        "optimal_minutes": exact,
        "optimal_logdet": log_volume(best),
        "greedy_d_efficiency": min(
            1.0, np.exp((log_volume(optimized) - log_volume(best)) / len(NAMES))
        ),
        "selected_minutes_in_greedy_order": chosen,
        "reference_minutes": reference,
        "selected_logdet": log_volume(optimized),
        "reference_logdet": log_volume(scheduled),
        "baseline_logdet": log_volume(information(baseline, nominal, vessels)),
    }
    (output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    for name in trials:
        summary = summaries[name]
        print(
            f"{name:>8} plateau={summary['estimate']['plateau']:.3f} "
            f"profile={summary['plateau_95pct_profile_components']}"
        )
    print("Greedy extra times:", sorted(chosen))
    print("Best of all four-time schedules:", exact)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/trials.csv")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--profile-points", type=int, default=81)
    args = parser.parse_args()
    if args.bootstrap < 0 or args.profile_points < 5:
        parser.error("require nonnegative bootstrap count and at least five profile points")
    run(args.data, args.out, args.bootstrap, args.profile_points)
