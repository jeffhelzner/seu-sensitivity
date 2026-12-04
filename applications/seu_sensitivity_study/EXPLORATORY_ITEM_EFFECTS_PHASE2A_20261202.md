# Exploratory Item Effects, Phase 2a Record (December 2, 2026)

Status: **exploratory, not preregistered; adds no decision.** This note records Phase 2a of the
[specification](EXPLORATORY_ITEM_EFFECTS_20261202.md). The specification itself is unchanged: it is hash-bound into
every launch manifest. Departures from it are listed below. No real choice was fitted, no provider was called, and
nothing was committed or pushed.

## Authorization

On 2026-12-02 the author replied "i approve." to the Phase 1 report. That report asked for Phase 2a and, after the
benchmark runtimes are reported, 196 further simulation fits.

The reply is read as authorizing Phase 2a only:

- the new models and their non-sampling checks, including log-density evaluation;
- the NumPy prior predictive and T1 calibration;
- **four benchmark simulation fits**.

This follows the specification's sequencing (section 9: the estimates are "reported before 2b starts"). The 196
Phase 2b fits have not been prepared or run.

## What was done

| Step | Result | Record |
|:--|:--|:--|
| New Stan models M1, M2, M3 | Parsed, compiled (CmdStan 2.37, arm64) | `models/h_m01_item_effects.stan`, `models/h_m01_item_effects_menu.stan`, `models/h_m01_item_effects_size_by_arm.stan`; `build/build_record.json` |
| Library | Blocks and bases, Stan inputs, NumPy simulator, summary statistics | `applications/seu_sensitivity_study/item_effects.py` |
| Unit tests | 11 passed | `applications/seu_sensitivity_study/tests/test_item_effects.py` |
| Log-density checks | All passed (below) | `checks/logprob.json` |
| Prior predictive (NumPy, 1,000 draws per model and group) | Provisional priors retained (below) | `checks/prior_predictive.json` |
| T1 calibration (NumPy, 200 replicates per grid point) | k = 0.25, m = 1.5 in all three designs | `calibration/t1_calibration.json` |
| Plan, truths and all 80 simulated datasets | 200 planned fits, 4 authorized | `plan.json`, `datasets/` |
| Four benchmark fits | All passed the frozen gates | `fits/`, `benchmark_report.json` |

The runner is `local/item_effects_simulation_20261202.py`, which is git-ignored. Output paths are relative to
`applications/seu_sensitivity_study/results/item_effects_simulation_20261202_v1/`, also git-ignored.

**Log-density checks.** These ran at four shared parameter points per design (venture and matched), with choices
simulated under T0.

- With the new terms switched off, each extension differs from its parent by a constant across points: M1 with ζ = 0
  from frozen M0, M2 with u = v = 0 from M1, and M3 with ξ = 0 from M1. The constant is the prior and Jacobian of
  the fixed extra parameters.
- Switching the item, menu and slope terms on changes the log density by 0.4 to 2,026 units. In every case this
  equals an independent NumPy likelihood difference to within 1e-6.

## Departures from the specification

1. **No Stan simulator file.** Datasets are drawn by the NumPy simulator in the library: the Gumbel-max rule on the
   same working values, verified against softmax probabilities in the unit tests. The T1 calibration uses the same
   generator, so calibration and campaign data come from one code path. The planned
   `models/h_m01_item_effects_sim.stan` was not created.
2. **Maximizer convention.** Section 2.2 of the specification counted non-maximizing choices with the A3 near-tie
   tolerance (1e-12). The simulation statistics use the exact rule of the A4 checks, which reproduces the reported
   values (venture 0.9183 and 0.863). Under the near-tie tolerance the venture maximizer share is 0.9206. No
   interpretation in section 2.2 depends on the difference.
3. **Simulation storage.** M0 is the frozen model, so its simulation fits write every per-row generated quantity:
   about 2.4 GB per venture or hiring fit and 1.4 GB per matched fit. The 70 M0 simulation fits would use about
   146 GB. The new-model simulation fits use 0.16–0.36 GB each, about 28 GB for the remaining 126. The Phase 2
   total is therefore about 175 GB, not the specification's 20–60 GB. 657 GiB was free.

## Prior predictive: decision and a finding

The provisional τ prior behaves as intended. Across groups, the prior median alignment share is 0.90–0.92, and
2–6% of prior mass lies below 0.5. The menu and size-slope priors produce nothing extreme. **All provisional priors
are retained.**

The finding concerns the frozen sensitivity priors, which the specification keeps unchanged. The observed pooled
maximizer shares are 0.918 (venture), 0.923 (hiring) and 0.930 (matched).

| Model | Upper end of the 90% prior-predictive interval for the maximizer share |
|:--|:--|
| M0 | 0.915–0.920 |
| M1–M3 | 0.81–0.84 |

Item effects add departures, so matching the data needs larger sensitivities than the frozen $\gamma_0$ prior
favours. The likely consequence is a downward pull on item-adjusted sensitivity. The specification already
tracks this (section 7, item 7, the prior-tail excursion) and Phase 2 measures it (the "biased" classification).
No prior was changed.

## T1 calibration

| Design | Observed maximizer / same-item | Simulated at the chosen (k = 0.25, m = 1.5) |
|:--|:--|:--|
| Venture | 0.918 / 0.863 | 0.908 / 0.860 |
| Hiring | 0.923 / 0.896 | 0.922 / 0.898 |
| Matched | 0.930 / 0.888 | 0.918 / 0.887 |

k = 0.25 is the smallest value in the fixed grid, so the optimum may lie below it. Matching the aggregate
statistics therefore requires only small item effects. The true alignment shares in T1 are about 0.89–0.99, and
1.0 for o3-mini. T1 is consequently a demanding test of separability.

## Benchmark fits

Settings: four chains, 1,000 warmup and 1,000 sampling iterations, `adapt_delta` 0.99, maximum tree depth 12, seed
20261010, run one at a time. All four passed the frozen gates.

| Fit | Sampling (s) | s per iteration | Mean tree depth | Max R-hat | Min bulk / tail ESS | Chains (MB) |
|:--|--:|--:|--:|--:|--:|--:|
| M1, T1-venture, dataset 1 | 409 | 0.205 | 6.66 | 1.0071 | 853 / 1,123 | 205 |
| M1, T1-matched, dataset 1 | 309 | 0.155 | 7.25 | 1.0050 | 1,107 / 790 | 157 |
| M2, T2-venture, dataset 1 | 593 | 0.297 | 7.00 | 1.0080 | 824 / 1,147 | 356 |
| M3, T3-venture, dataset 1 | 469 | 0.234 | 6.75 | 1.0058 | 1,573 / 1,553 | 207 |

None had divergences or saturated tree depth. Relative to the frozen model's arm64 per-iteration rate, the new
models are about 1–3.6× slower, at the low end of the assumed multipliers.

**Sanity look at single datasets.** These are not Phase 2 summaries and support no conclusion.

| Fit | τ covered | Cell log sensitivities covered | Median error of cell log sensitivity |
|:--|:--|:--|:--|
| M1, T1-venture | 5 of 6 | 16 of 18 | +0.036 |
| M1, T1-matched | 9 of 12 | 27 of 36 | −0.125 |

- In M2, both menu scales were covered (0.45 and 0.38, true value 0.4).
- In M3, the arm slopes were shrunk toward their mean. GPT-4o-mini and Haiku 4.5 have true slopes of 0; the
  estimates were 0.079 and 0.049.

## Re-estimated runtime and storage

| Block | Fits | Serial time, point (range) |
|:--|--:|:--|
| Phase 2b, new models | 126 | 14.9 h (11–30 h) |
| Phase 2b, M0 | 70 | 2.9–6.5 h, from arm64 production rates |
| **Phase 2b total** | **196** | **about 20 h (14–36 h); about 10 h (7–18 h) of wall-clock time at two concurrent fits** |
| Phase 3 at frozen settings | 14 | 3.4 h (2.5–6.7 h) |

The new-model point estimates use the benchmark rate for each model and design. Hiring M1 is assumed to run like
venture M1, and matched M2 to scale from matched M1 as venture M2 does from venture M1. The ranges are 0.75–2× the
point estimates, to allow for variation across datasets and for two concurrent fits.

Phase 2b storage is about 175 GB (Departure 3).

## For the author

1. **Phase 2b.** Authorize the 196 remaining simulation fits, about 10 hours of wall-clock time. Without that
   statement, nothing further runs.
2. **M0 simulation storage.** Either accept about 146 GB of M0 simulation chains, or allow each M0 simulation fit's
   full chains to be deleted after its hash-verified parameter projection and its `y_pred` columns are saved.
3. **Frozen sensitivity priors.** Proceeding as specified measures their pull through the "biased" classification.
   A wider-$\gamma_0$ variant of M1 (like prior L) would be a new fit and would need a dated addendum and new
   authorization. The recommendation is to decide after seeing Phase 2b.

## Records

| Item | SHA-256 |
|:--|:--|
| `models/h_m01_item_effects.stan` | `05a5b6164186c507f3efc625519caf4ae3a21a70920361fff15eb24d57d0fd9b` |
| `models/h_m01_item_effects_menu.stan` | `cdd7d3fdc093cbecfa6051452d4e56ad42911e4bb0cfa2405f61fa26b772e7e1` |
| `models/h_m01_item_effects_size_by_arm.stan` | `891d569f6386c0e3c4ba30050e19d1408fd83f231df6177e69224cc74e59211e` |
| `applications/seu_sensitivity_study/item_effects.py` | `c50d3ea8c2f8e878128dc5755298e6bae150489d3a5e6ce0170ebaae699ae420` |
| `applications/seu_sensitivity_study/tests/test_item_effects.py` | `eae42620980e66bf1a90746298174294edf4c5059b5c8b3d0dc3e3fc63c4cd01` |
| `local/item_effects_simulation_20261202.py` | `d055d31f623b56ec9dc1b4081193e1c32bf76acdebcc43f6a740c818d185395b` |
| `build/build_record.json` | `19bfc4447e51c6c20a7484685415cfbd5de5af08fb6569a0333a89dcfeae72b5` |
| `authorization.json` | `5559bca86bd10ceed109a7622bf98b06331834ab204fbf14271d2328bb362e97` |
| `checks/logprob.json` | `213b8de2aa45021467cbc4c3c02269d72175bd0e62a5379dbee9b926710a0f33` |
| `checks/prior_predictive.json` | `e8160fdffb966449614fa4d9a3696f1604660775cce1f609b690b4cefd299f72` |
| `calibration/t1_calibration.json` | `a7ecd6fc045992ff1f6fa06d2973081a5eb8435fb9a14556d5755a79b58a5a7e` |
| `plan.json` | `a705b56f83d4c00415e541ed8fdc7538f91afde6f43ac431acdb3106cfbcb879` |
| `benchmark_report.json` | `dccf421e58e7ff6563f19e1cf359e11a13601e5b71c0d5288dbb88abe6e93a62` |
