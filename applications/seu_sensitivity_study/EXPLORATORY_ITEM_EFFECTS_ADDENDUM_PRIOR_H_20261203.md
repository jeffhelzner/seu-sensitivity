# Exploratory Item Effects, Addendum: Prior-H Variant of M1 (December 3, 2026)

Status: **exploratory, not preregistered; adds no decision.** This addendum to the
[specification](EXPLORATORY_ITEM_EFFECTS_20261202.md) responds to the Phase 2 finding that the frozen sensitivity
priors attenuate the most sensitive arm ([Phase 2 results](EXPLORATORY_ITEM_EFFECTS_PHASE2_RESULTS_20261203.md),
point 4). The specification itself is unchanged.

The addendum was written before any M1H fit. The only computation behind it was compiling the model and
evaluating its log density at fixed points, with no sampling.

## Authorization recorded

On 2026-12-03 the author replied to the three decisions in the Phase 2 results:

| Decision | Reply | Reading |
|:--|:--|:--|
| 1. Prior-H variant of M1 | "go with your recommendation" | Draft this addendum, implement and check the variant without sampling, and stop for review before its 30 validation fits |
| 2. M2 in Phase 3 | "go with your recommendation" | Keep the three real M2 fits for the size slope only; report both menu scales as not estimable at this design |
| 3. Phase 3 | "I approve" | 17 real-data fits (the 14 of specification section 6 plus 3 M1H fits), held until the M1H validation is reported so that they run as one set |

**Not yet authorized:** the 30 M1H validation fits below. They need the author's statement after reviewing this
addendum.

## The variant

**M1H** is M1 under the prior scales of Amendment 7's prior H. Prior H relaxes both sources of between-cell
shrinkage, which is what attenuates the arm contrasts. Prior L would widen only the common level, which cancels in
contrasts. Everything else is unchanged:

- likelihood, item-effect structure and bases;
- the τ prior, half-normal with scale 0.1;
- data, settings and the frozen gates.

| Prior | M1 (frozen primary) | M1H (prior H) |
|:--|:--|:--|
| $\gamma_0$ | N(2.5, 0.5) | N(2.5, 0.5) |
| Each arm and instruction coefficient | N(0, 0.5) | **N(0, 1.0)** |
| $\sigma_{\mathrm{cell}}$ | half-normal, scale 0.3 | **half-normal, scale 0.6** |
| $\gamma_{\mathrm{size}}$ | N(0, 0.2) | N(0, 0.2) |

**Implementation:** `models/h_m01_item_effects_prior.stan`, a parameterized sibling of M1 with the primary
priors supplied as data, like `h_m01_size_assessment_anchored_prior`. It saves no constant generated quantity, so
the frozen diagnostics apply unchanged; the prior settings are bound through the hash of each input. It was
compiled into `build_prior_h/`.

**Checks** (`checks/logprob_prior_h.json`): log-density evaluation at four shared points per design (venture and
matched), with simulated choices. Both passed:

- at the primary settings, M1H equals M1 (difference exactly 0 at every point);
- at prior H, it differs from its primary-settings value by exactly the analytic prior terms (to about 1e-12).

**Reading.** M1H is a prior-sensitivity annotation of M1, as prior H is for the frozen model. A decision-rule label
that differs between M1 and M1H is annotated *prior-sensitive under H*. Neither model is declared correct.

## Validation (30 simulation fits, awaiting authorization)

**Data.** M1H is fitted to the existing datasets T0-venture, T1-venture and T1-matched, 1 through 10 each. Their
hashes are bound in `plan.json`; no new dataset is drawn.

**Settings.** As for the Phase 2 simulation fits:

- four chains, 1,000 warmup and 1,000 sampling iterations;
- `adapt_delta` 0.99, maximum tree depth 12, seed 20261010;
- frozen gates, 3-hour stop per fit, two fits at a time;
- no retry or replacement.

**Estimate.** Based on M1's Phase 2 times (median 532 s venture, 424 s matched): about 4 hours serial and 2 hours
of wall-clock time, about 6 GB of chains.

**Summaries.** The section 5.4 summaries, computed by the existing report code, set against M1 on the same
datasets.

**Criteria for a clean validation, fixed now.** M1's values are taken from the Phase 2 report.

1. **Sampler:** at most 2 of 10 fits sampler-invalid in each scenario.
2. **No invention:** under T0-venture, no arm has a posterior median alignment share below 0.9 in 2 or more valid
   datasets.
3. **Less attenuation of GPT-4o:** GPT-4o's arm-level |error / half-width| is smaller under M1H than under M1 in
   all three T1 rows (M1: −1.23 venture; −1.87 matched procurement; −1.32 matched hiring), and at most 0.5 in at
   least two of them.
4. **No more bias overall:** the count of *biased* labels among the T1 arm-level and contrast estimands is no
   larger than under M1. M1's counts are 9 of 13 for venture (arms and RQ1) and 5 of 18 for matched (arm-task
   levels and RQ5).
5. **Intervals no narrower relative to spread:** the median dispersion ratio across those T1 estimands is at most
   1.2 in each design.

**If all five hold**, the three real M1H fits run with the other Phase 3 fits. **If any fails**, the result is
reported, the three M1H real fits are not run without a further decision by the author, and the other 14 Phase 3
fits are unaffected. The criteria are descriptive and fixed in advance. They are not calibrated tests.

## Phase 3, as authorized

| Model | Data | Fits | Notes |
|:--|:--|--:|:--|
| M1 | venture, hiring, matched; full data | 3 | |
| M2 | venture, hiring, matched; full data | 3 | Size slope only; both menu scales reported as not estimable |
| M3 | venture, hiring; full data | 2 | |
| M1 | venture, hiring, matched; presentation 1 only and presentation 2 only | 6 | Held-out comparisons |
| M1H | venture, hiring, matched; full data | 3 | Only if the validation is clean |
| **Total** | | **17** | |

**Settings.** Frozen production settings: four chains, 1,000 warmup and 4,000 sampling iterations, `adapt_delta`
0.99, maximum tree depth 12, seed 20261010, 12-hour stop. Each fit saves all per-row generated quantities.

**Estimate.** About 4 hours serial, from the Phase 2a benchmarks. The Phase 3 runner, its input preparation, and
the binding of these inputs to the hash-verified prepared data will be written after the validation is reported.

## Records

| Item | SHA-256 |
|:--|:--|
| `models/h_m01_item_effects_prior.stan` | `468a23cabecc052c0078cbb65fdddcc86c3487c26cca2f2d41dc5b07f0e8f3a1` |
| `local/item_effects_prior_h_20261203.py` (git-ignored) | `0f9ce698bbc952fde95ef217451eca7582ef4d5e6f50f0275ec71f7557cdce7e` |
| `build_prior_h/build_record.json` | `fa037b27f184a79a59cc33f1fd8898f0d53d211078ab5274da8088cec9acf1a7` |
| `checks/logprob_prior_h.json` | `0dd2637df5acc58464ea029f1eba7349e7cd4a01e44652d4939f9fe27aed91c0` |

The last two paths are relative to `applications/seu_sensitivity_study/results/item_effects_simulation_20261202_v1/`
(git-ignored).
