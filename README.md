# Dissolution sampling

```sh
python -m pip install -r requirements.txt
python run_study.py
python -m unittest
```

- Compare the plateau profiles in `results/` for the early and extended trials.
- `python make_trials.py` rebuilds the simulated four-vessel trials. Gaussian assay error has SD 0.018.
- The profile cutoff is approximate near a bound. Bootstrap bands are pointwise.
- The four proposed times use the generating curve as the nominal model. Try designing from the early trial alone.

Background: Pourmohamad, Oliva Avilés and Richardson (JRSS C, 2022).
