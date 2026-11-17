# Exploratory Position-Stable Resampling: Specification (November 14, 2026)

Status: **exploratory, post hoc, not preregistered.** Written before any of the fits below was prepared or run.
It adds no decision and cannot confirm, cancel or replace any result in the
[results report](../../reports/applications/seu_sensitivity_study/02_results.qmd). The preregistered
position-stable result (balancing seed 42) remains the reported robustness result.

## Authorization

On 2026-11-13 the analysis was described to the author as "about 42 small fits (20 balancing draws per pool plus
two all-eligible fits)", to be "specified in a dated note before running and reported whatever it shows". On
2026-11-14 the author replied: "ok, go ahead and run". This authorizes the 42 fits specified here and nothing
else: no retry, no replacement fit, no provider call, no commit and no push.

## Why

Round-3 review finding 4 of the results report: the preregistered position-stable subset balances menu sizes by
discarding eligible stable menus at random, using one seed (42). Venture keeps 36 of 49 eligible menus and hiring
48 of 61. Changed labels could therefore depend on which eligible menus were discarded. This analysis describes
that dependence. It does not address the more basic qualification that the subset is selected on observed
agreement.

## What is known at the time of writing

All primary, sensitivity and predictive-check results are known, including the seed-42 position-stable results
(6 of 10 venture and 7 of 10 hiring estimands change sign or decision label). The number of eligible stable menus
by size is known: venture 14, 11, 15, 9 and hiring 12, 17, 17, 15 at sizes 2, 4, 6, 8. Which menus any other seed
selects has not been computed, and no fit on any other subset exists.

## Subsets

For each primary pool (venture, hiring), 21 subsets of the menus that were stable in every one of the 18 cells:

1. **All eligible.** Every stable menu, without size balancing
   (`diagnostics.size_balanced_stability_subset(..., balance=False)`): 49 venture and 61 hiring menus.
2. **Twenty balanced draws.** The preregistered rule unchanged
   (`diagnostics.size_balanced_stability_subset(..., seed=s)`), with balancing seeds `s = 1, 2, ..., 20`. Each
   draw keeps 9 menus per size in venture and 12 in hiring.

The seeds are fixed here and are not chosen after looking at any subset. A draw that selects exactly the same
menus as an earlier draw is fitted once and counted once; a draw identical to the seed-42 subset is still fitted
and is flagged. The seed-42 subset itself is not refitted; its existing results are quoted for comparison.

The 20 draws share most of their menus (each keeps 36 of 49, or 48 of 61). They are not independent replicates,
and their results are never pooled into one posterior or treated as a sampling distribution.

## Model, data and sampler

Everything except the retained menus is identical to the preregistered position-stable fits
(`local/stable_subset_fits_20261104.py`):

- the hash-verified primary payload at utility midpoint 0.5, restricted to both presentations of the subset's
  menus in all 18 cells, with the menu-size covariate re-centred on the subset's mean size;
- the frozen model `h_m01_size_assessment_anchored`, primary priors, expected utilities, design and cell order;
- the verified arm64 executable;
- four chains, 1,000 warmup and 4,000 sampling iterations per chain, `adapt_delta` 0.99, maximum tree depth 12,
  seed 20261010;
- the frozen sampler gates.

Fits run one at a time. Full chains are kept (about 1.5 to 2.6 GB per fit, roughly 75 GB in all); a fit does not
start with less than 20 GiB free.

## Failure handling

- A fit that completes but fails a sampler gate is recorded as sampler-invalid, is excluded from every summary,
  and is counted. It is not retried or replaced, and the sequence continues.
- A fit that crashes, exits with an error, or exceeds one hour of wall-clock time stops the sequence for review.
  The two existing position-stable fits each took under three minutes.
- Prepared inputs and outputs are never overwritten.

## Estimands and summaries

The ten estimands of each pool's primary family, computed with the canonical reporting functions: the seven RQ1
contrasts, the two RQ2 contrasts and the size slope. For each subset and estimand: posterior median, central 90%
interval, median sign, and the label the preregistered decision rule would assign. These labels are annotations.

Reported for each pool:

1. For the all-eligible subset: every estimand next to the primary (all menus) and seed-42 values, with whether
   the median sign or the label differs from the primary fit.
2. For the 20 draws, per estimand: the number of sampler-valid distinct draws; how many have the same median sign
   as the primary fit; how many have the same label as the primary fit; how many have the same label as the
   seed-42 subset; the count of each label; and the minimum, median and maximum of the posterior medians.
3. For every subset: the number of the ten estimands whose sign or label differs from the primary fit (the
   quantity reported as 6 of 10 and 7 of 10 for seed 42), listed for each draw and summarized by its minimum,
   median and maximum.
4. For every subset: the number of menus, observations, and menus on which all 36 observations chose the same
   item.
5. Sampler diagnostics and the number of sampler-invalid fits.

No other summary is planned. Any further analysis of these fits would be reported as an addition made after
seeing them.

## Interpretation, fixed in advance

- If most draws reproduce the seed-42 changes, the non-confirmation does not depend on the balancing draw. The
  subset remains outcome-selected, so this would not show that the primary estimates are biased.
- If the labels vary widely across draws, individual seed-42 label changes should not be read as stable features
  of the position-stable menus. This would not restore the primary results on that subset either, because the
  prespecified check asked for sign stability and did not find it.
- The all-eligible fit drops the balancing that was prespecified to keep the size slope estimable. Its size
  slope is reported with that caveat.
- Whatever is found is reported in full in the article, labelled exploratory, in a robustness subsection and an
  appendix table. The results report's text, tables and decisions are unchanged.

## Records

Runner: `local/stable_resampling_fits_20261114.py` (`--prepare`, `--run`, `--report`). Output:
`applications/seu_sensitivity_study/results/position_stable_resampling_20261114_v1/`, holding the authorization,
toolchain, the SHA-256 of this specification, the subset plan, each fit's bound inputs, chains, diagnostics and
fit report, and `resampling_report.json`.
