# GBM Toolbox vs. VBA Toolbox — observation-only comparison

Simulates three datasets (continuous, binary, categorical outcomes), fits each
with **both** GBM Toolbox (Python) and the VBA Toolbox (MATLAB), and compares
the parameter estimates subject by subject.

All three models are **observation-only**: no hidden-state dynamics and no
evolution parameters, so the only thing being compared is the inference
scheme — MAP/Laplace against Variational Laplace.

## Files

| file | role |
|---|---|
| `compare_gbm_vba.ipynb` | the notebook; run it top to bottom |
| `simulate.py` | generative equations for the three datasets |
| `fit_vba.m` | loops over subjects and calls `VBA_NLStateSpaceModel` |
| `build_notebook.py` | regenerates the notebook (`python build_notebook.py`) |

`sim_data.mat` and `vba_fits.mat` are produced at run time and can be deleted.

## Running

The notebook shells out to MATLAB itself, so a single top-to-bottom run does
everything. Edit the two paths in section 1 if your installs differ:

```python
MATLAB = "/Users/gino.diez/Applications/Matlab_R2025b.app/bin/matlab"
VBA_PATH = "/Users/gino.diez/Documents/MATLAB/VBA-toolbox-master"
```

```bash
jupyter notebook compare_gbm_vba.ipynb
```

## Results (20 subjects, 200 trials, seed 1; 14 December 2026)

The regenerated notebook completed all code cells, including actual MATLAB/VBA
fitting and all six plots, with MATLAB R2025b Update 6. All 60 GBM subject
fits had valid Laplace posteriors; all 60 VBA evidences were finite.

The noise column compares **posterior mean SD** under both approximations.
GBM uses `exp(mu_log_SD + Var(log_SD)/2)` from its Gaussian Laplace posterior.
VBA uses `sqrt(b) * Gamma(a-1/2)/Gamma(a)` for Gamma(shape `a`, rate `b`)
precision, when `a > 1/2`. The driver explicitly sets its Gamma(shape=1,
rate=1) precision prior to match GBM. Saved VBA Gamma parameters independently
reproduce its mean-SD calculation in SciPy.

| model | parameter | r(GBM,VBA) | MAD | r(GBM,true) | r(VBA,true) |
|---|---|---|---|---|---|
| continuous | intercept | 1.0000 | 0.0000 | 0.9947 | 0.9947 |
| continuous | slope | 1.0000 | 0.0000 | 0.9936 | 0.9936 |
| continuous | posterior mean SD | 1.0000 | 0.0053 | 0.9764 | 0.9764 |
| binary | b0 | 1.0000 | 0.0005 | 0.9505 | 0.9506 |
| binary | b1 | 1.0000 | 0.0011 | 0.9690 | 0.9690 |
| categorical | a1 | 1.0000 | 0.0005 | 0.9410 | 0.9411 |
| categorical | b1 | 1.0000 | 0.0025 | 0.8735 | 0.8734 |
| categorical | a2 | 1.0000 | 0.0009 | 0.8597 | 0.8595 |
| categorical | b2 | 0.9999 | 0.0037 | 0.7847 | 0.7808 |

These are fresh results for the corrected comparison. Earlier noise-SD
numbers compared different point summaries: GBM's `exp(MAP log SD)` and VBA's
`1/sqrt(E[precision])`. They are not directly comparable to the current
posterior-mean-SD column. Matching priors and posterior functionals still does
not make the two approximations or their evidence estimates identical; this
simulation does not establish general numerical equivalence or coverage.

A separate 2-subject, 40-trial check also completed all calculations. The
first full notebook attempt stalled while capturing MATLAB output through
pipes, although MATLAB had written its results. The notebook now writes
MATLAB output to `vba_fit.log`, checks the exit code, and completes normally.
For a short execution check, change `N_SUBJECTS` and `N_TRIALS` in setup.

## Convention differences worth knowing

These are the things that silently fit the wrong model if you get them wrong:

|  | GBM Toolbox | VBA Toolbox |
|---|---|---|
| observation returns | **logits** (toolbox applies sigmoid/softmax) | **probabilities** (you apply the link) |
| categorical `y` | integer labels `0..K-1` | one-hot, `K x T` |
| null evolution | omit `evolution` and the evolution prior | `f_fname = []`, `dim.n = 0` |
| Gaussian noise | `Ga(1,1)` on precision, fitted as `log_observation_sd` | explicit `Ga(1,1)` precision prior in this driver |
| evidence | Laplace log-evidence | variational free energy `F` |

In GBM Toolbox an observation-only model simply omits the `evolution`
function and the evolution prior; `theta` is then an empty vector.

The driver explicitly matches GBM's `Ga(1, 1)` prior on observation precision.
GBM Toolbox evaluates the exact transformed density in `log_observation_sd`,
including its Jacobian, inside a joint MAP/Laplace fit. VBA updates precision
as a separate conjugate variational factor. Matching priors does not make
the posterior approximations or evidence estimates identical.

Note that the observation function returning logits does not hide the
probabilities: `fit.output.prediction` holds `p(y=1)` for Bernoulli and the
full per-class probability vector for categorical outcomes. Section 6 of the
notebook plots these.
