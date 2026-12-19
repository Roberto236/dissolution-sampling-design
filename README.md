# Dissolution sampling design

How much can the early part of a curve tell us about its plateau? This numerical study fits a two-rate release curve to simulated observations. Four replicate series cover the first ten minutes. A separate synthetic trial continues to 150 minutes.

## Run the example

```sh
python -m pip install -e .
python run_study.py --out results
python -m unittest discover -v
```

Python 3.9 or later is required. The installed command is `dissolution-sampling-design`. Run `python make_trials.py --seed 463 --output sample.csv` to reproduce the [input](dissolution_design/data/trials.csv). The example uses independent Gaussian errors with standard deviation 0.018.

## Read the comparison

The model combines two exponential curves with a shared plateau. Ordering the rates by a positive gap keeps their labels fixed. The optimizer tries four initial values and uses analytic derivatives. The profile calculation fixes the plateau in turn and refits the other three parameters.

- `curves.png` shows the observations, fitted curves, generating curve and pointwise bootstrap bands. Use `--bootstrap 0` to skip resampling.
- `plateau_profile.png` and the two profile CSVs show how strongly the data constrain the plateau. The nominal 95% cutoff is approximate near a parameter bound.
- `summary.json` records parameter estimates, scaled singular values, accepted plateau intervals and the proposed additional times.

The schedule uses the **early fit** as its nominal curve. The generating parameters appear in the plot for comparison only. The program compares greedy selection, direct enumeration of all 1,001 four-time schedules and a fixed reference schedule. For the bundled data both search methods choose 15, 40, 55 and 150 minutes. D-efficiency compares determinants of local information matrices on the fourth-root scale. These results describe this synthetic example and depend on the nominal fit.

## Further work

How much does the schedule change across plausible points along the early plateau profile? Compare a design optimized at one point with a design that guards against the worst case across that profile. The [design module](dissolution_design/design.py) exposes the information matrix and the two search methods.

Background reading includes the work of Pourmohamad, Oliva Avilés and Richardson (JRSS C, 2022). The [MIT license](LICENSE) covers the code.
