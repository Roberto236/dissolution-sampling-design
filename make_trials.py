import argparse
import csv
from pathlib import Path

import numpy as np

from dissolution_design.kinetics import EARLY_TIMES, OBS_SD, TRUTH, release


def generate(destination, seed):
    rng = np.random.default_rng(seed)
    schedules = {
        "early": EARLY_TIMES,
        "extended": np.r_[EARLY_TIMES, 15, 25, 40, 65, 100, 150],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial", "vessel", "minutes", "released_fraction", "assay_sd"])
        for case, times in schedules.items():
            for vessel in range(1, 5):
                observations = release(times, TRUTH) + rng.normal(0, OBS_SD, times.size)
                writer.writerows(
                    (case, vessel, t, f"{y:.7f}", OBS_SD) for t, y in zip(times, observations)
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=463)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "dissolution_design/data/trials.csv",
    )
    args = parser.parse_args()
    generate(args.output, args.seed)
