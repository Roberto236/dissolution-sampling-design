# Dissolution sampling design

The simulated curve levels off at 91% release. Using only the first ten minutes of data, the model estimates 100%.

The two [simulated trials](dissolution_design/data/trials.csv) use the same release curve and four vessels each. One trial stops at ten minutes. The other runs to 150 minutes.

| Last sample | Fitted plateau | Nominal 95% profile interval |
| --- | ---: | ---: |
| 10 min | 1.000 | 0.476 to 1.000 |
| 150 min | 0.882 | 0.864 to 0.904 |

The early fit hits the upper bound. The profile in `results/plateau_profile.png` shows why a lower plateau still fits the data once we adjust the two rates and the fraction released by the faster process. The usual likelihood cutoff is approximate near the bound.

## Choosing four more sample times

Starting from the early fit, the greedy search picks 150 minutes first, then 40, 55 and 15. At each step it takes the time that gives the largest determinant of the information matrix for the two-rate model. Checking all 1,001 four-time schedules gives the same set for this fit.

```sh
python -m pip install -e .
python run_study.py --out results
python -m unittest discover -v
```

`results/summary.json` compares the schedules with a fixed reference. `results/curves.png` shows the fitted curves and pointwise bootstrap bands. Use `--bootstrap 0` to skip resampling.

To reproduce the observations, run `python make_trials.py --seed 463 --output sample.csv`. The simulation adds independent Gaussian errors with standard deviation 0.018.

For a Gaussian process approach to comparing dissolution curves, see [Pourmohamad, Oliva Avilés and Richardson (2022)](https://doi.org/10.1111/rssc.12535).

Python 3.9+ · Installed command `dissolution-sampling-design` · [MIT license](LICENSE)
