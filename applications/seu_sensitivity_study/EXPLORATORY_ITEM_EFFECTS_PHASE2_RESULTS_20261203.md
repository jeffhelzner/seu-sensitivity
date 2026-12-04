# Exploratory Item Effects, Phase 2 Results (December 3, 2026)

Status: **exploratory, not preregistered; adds no decision.** This note covers the simulation campaign specified in
section 5 of the [specification](EXPLORATORY_ITEM_EFFECTS_20261202.md) and summarizes what the design can separate,
before any real-data fit. Phase 2a is recorded in [its own note](EXPLORATORY_ITEM_EFFECTS_PHASE2A_20261202.md).

No real choice was fitted, no provider was called, and nothing was committed or pushed.

Every number below is copied from generated artifacts in
`applications/seu_sensitivity_study/results/item_effects_simulation_20261202_v1/` (git-ignored):

- `phase2_report.json` (SHA-256 `49ef78a974c96b3a9eef5751e494074f951f06734bfbd271917cb3e2ff37612e`);
- `phase2_tables.md` (SHA-256 `379bc21f962abf62a9dc68da08a2e6f09e5bcf20be290b0915484ea31a30c0c2`), which has the
  complete tables.

The report was produced by `local/item_effects_phase2_report_20261202.py`.

## Authorization and conduct

On 2026-12-02 the author approved three things:

- **Phase 2b fits:** "1, yes, u authorize" (the 196 remaining simulation fits).
- **Chain deletion:** "2. delete after its hash-verified parameter projection and replicated choices are saved" (M0
  simulation chains).
- **Priors:** "3. go with your recommendation" (keep the frozen priors and decide on a wider-γ₀ variant after
  Phase 2b).

The campaign ran under `local/item_effects_campaign_20261202.py`, two fits at a time, from 12:35 on 2026-12-02 to
04:15 ET on 2026-12-03. It made no retries or replacements. For all 70 M0 fits, the full chains were deleted only
after the projections were hash-verified and the post-warmup `y_pred` was saved and reloaded identically. The
Phase 2b results folder holds 48 GB.

**Sampler validity.** 177 of the 200 planned fits passed the frozen gates. The 23 sampler-invalid fits are
excluded from every summary.

| Model | Sampler-invalid |
|:--|:--|
| M0 | 2 of 70 |
| M1 | 8 of 80 |
| M2 | 12 of 30 |
| M3 | 1 of 20 |

- **Most failures were marginal:** R-hat between 1.010 and 1.013, or a single divergence, at these shorter runs
  (1,000 sampling draws per chain).
- **M2's failures were not marginal.** They come from the arm-by-menu scale, with bulk or tail ESS of 113–496 and
  R-hat up to 1.022. Half of M2's fits on its own T2 data failed: 5 of 10 in venture and 5 of 10 in matched.
- **The early-stop rule did not fire.** It counts sampler-invalid fits among each model's first ten completed
  fits.

**Classification counts.** The specification's thresholds are counts out of ten datasets. Where exclusions leave
fewer valid fits, the counts below are out of the valid fits, so a threshold of "8 or more" becomes stricter.
Where that matters, it is noted.

## What the design can separate (specification section 5.4)

**1. M1 does not invent item effects.** Under T0, the posterior median alignment share was at or above 0.9 in
every valid dataset, for every arm and task block. This holds for M1, M2 and M3 on venture data and for M1 on
matched data: 0 of 30 blocks are classified as inventing. The posterior SD of τ was at most half its prior SD in
all of them, so the small τ estimates come from the data, not the prior.

Under T0, the extension also costs little precision. M1's interval widths are about 1.0–1.1 times M0's on
venture, and up to 1.4 times on matched.

**2. Small item effects reproduce the observed repetition excess, and M1 removes it.** In T1 the true alignment
shares are about 0.89–0.99.

| Model | Datasets flagging pool-level same-item repetition |
|:--|:--|
| M0 | 29 of 29 |
| M1 | 0 of 27 |

Under the same data, M0's errors are large:

| T1 design | M0: estimands covered | M0 dispersion ratio, median (max) | M1: estimands covered | M1 dispersion ratio, median (max) | M1 width relative to M0 |
|:--|:--|:--|:--|:--|:--|
| Venture | 50 of 144 | 2.07 (2.65) | 109 of 144 | 0.84 (1.13) | 1.1–1.85× |
| Hiring | 65 of 160 | 1.42 (2.37) | 138 of 160 | 1.02 (1.31) | 1.1–2.7× |
| Matched | 75 of 180 | 1.62 (4.42) | 117 of 144 | 0.75 (1.28) | 1.2–2.7× |

The dispersion ratio is the SD of the posterior medians across datasets divided by the median posterior SD; a
value above 1 means intervals too narrow for the model's own estimates (specification section 5.4).

- M0's arm sensitivities are biased low.
- Under T1, M0's coverage misses mix a change of estimand with dependence (specification section 5.4). The
  dispersion ratio is not affected by that mix: M0's intervals are too narrow for its own estimates, by up to
  2.7× in the pools and 4.4× in matched.

**3. α and τ separate in the hiring regime, partly in venture, and not at the matched design under the frozen
priors.**

- **τ is learned from the data for every arm.** The posterior SD was at most half the prior SD in every valid T1
  dataset.
- **τ is usually covered.** In the pools, 6–10 of 9–10 valid fits cover it; in matched, 4–8 of 8.
- **Classification ("α and τ separable"):**

| Design | Arms or blocks with true τ > 0 classified separable |
|:--|:--|
| Hiring | 4 of 5 arms |
| Venture | 2 of 5 arms (Haiku 4.5, Sonnet 4.5 thinking) |
| Matched | 0 of 10 arm-task blocks |

- **The failures come mainly from arm-level sensitivity, not τ.** GPT-4o's arm-level log sensitivity is biased
  low under M1:

| Design | GPT-4o error / half-width | GPT-4o covered |
|:--|:--|:--|
| Venture | −1.23 | 3 of 9 |
| Matched procurement | −1.87 | 0 of 8 |
| Matched hiring | −1.32 | 2 of 8 |

- **In matched, most blocks fall short of all-8-of-8 coverage.** Several miss by one; this is the stricter threshold
  caused by the exclusions.
- **RQ1 contrasts under M1 are affected.** The contrasts against GPT-4o inherit the bias, so their coverage in
  T1-venture is 3–8 of 9. The anthropic flagship-minus-small contrast, which does not involve GPT-4o, is covered
  in 6 of 9 in T1-venture and 9 of 10 in T1-hiring.
- **RQ2 contrasts are well recovered by M1** under T1 (9–10 of 9–10 valid fits), as expected for within-arm
  contrasts.
- **RQ5 under M1 at T1:** coverage is 5–8 of 8. GPT-4o and Sonnet 4.5 thinking are recovered; Sonnet 4.5 is
  covered in 5 of 8.

**4. The frozen sensitivity priors pull the highest-sensitivity arm down in every model.** This holds even
under T0 for the frozen model itself. There, GPT-4o's arm-level error is −0.78 half-widths (7 of 10 covered) and
Haiku 4.5's is +0.53. The contrasts against GPT-4o are biased toward zero (error / half-width of +0.5 to +0.95,
with coverage down to 6 of 10).

Item and menu effects absorb part of the variation in choices. That widens the gap between the sensitivities the
data need and what the frozen γ₀ and arm-coefficient priors favour, which is what the Phase 2a prior predictive
indicated. This is a simulation finding about attenuation at this design. It adds no decision and does not touch
any of the 26.

**5. M2: the menu scales are not separable at this design, and M2 is hard to sample, but menu clustering matters
for RQ6.**

- **The scales are not separable.** Under T2 (both true scales 0.4), each scale is covered in 3–4 of 5 valid fits.
  Its posterior SD is at most half its prior SD in 0–5 of them. Under T0, M2's posterior median scales are small,
  0.05 and 0.06.
- **Sampling is unreliable.** About half of M2's fits on its own data fail the gates at 1,000 draws (section on
  conduct).
- **The size slope does need menu clustering.** Under T2, M0 covers the size slope in 5 of 10 (dispersion ratio
  1.56), and M1 in 6 of 7 (1.61). M2 covers it in 5 of 5, with a dispersion ratio of 1.00 and 2.2 times M0's
  width.
- **Arm contrasts are biased under M2 too.** Under T2 its RQ1 contrasts against GPT-4o are biased toward zero
  (coverage 1–3 of 5), the same prior attenuation as in point 4.

**6. M3 recovers arm-specific size slopes, and the single pooled slope misleads when slopes differ.** Under T3,
the arm slopes are covered in 5–9 of 10, with median errors of at most 0.06 per alternative: shrinkage toward the
mean. M0's pooled slope is covered in 4 of 10 (dispersion ratio 1.54); M3's arm average is covered in 7 of 9.

**7. Ceilings largely disappear under M1.** In T0-matched data, the stated expected utilities make 2–6 cells per
dataset ceiling cells. Under M1, a cell was a ceiling cell in all 20 sampled draws in only one dataset, and in
only one cell. M1's item deviations break the ties.

## Implications for Phase 3, and the decision on priors

Under the decision rule in specification section 5.4, the separability results limit what Phase 3 can interpret.

- **Item effects.** Real-data M1 fits can estimate τ and the alignment share for every arm. Item-adjusted
  sensitivity contrasts can be interpreted in hiring and for some venture arms.
- **GPT-4o.** Under the frozen priors, its item-adjusted sensitivity and every contrast against it would be
  attenuated.
- **Matched RQ5.** The contrasts are reasonably recovered, but the arm-task levels are not classified separable.

**Recommendation on decision 3.** The Phase 2a record deferred a wider-γ₀ variant until now. The bias is
material: 1.2–1.9 half-widths for GPT-4o under M1, and present even in the frozen model. The recommendation is a
dated addendum specifying a parameterized sibling of M1 using prior H's scales, as already defined in Amendment
7: arm and instruction coefficients N(0, 1.0) and σ_cell half-normal with scale 0.6. Prior H relaxes between-cell
shrinkage, which is what attenuates the arm contrasts. Prior L widens only the common level, which cancels in
contrasts. The plan:

- Validate the variant on the existing T0-venture, T1-venture and T1-matched datasets: 30 simulation fits, about
  3–4 hours.
- Before any real fit, check that it reduces the bias without inventing structure.
- Fit it to the real data alongside M1.

It would remain a sensitivity annotation, like the prior-sensitivity fits of Amendment 7.

**M2.** The specification leaves the choice to the author: drop M2, or keep it and report its scales as not
estimable. The recommendation is to **keep the three real M2 fits for the size slope only** and report both menu
scales as not estimable at this design. The reasoning:

- The size slope is the quantity M2 recovers and that the other models misstate under menu clustering.
- The real fits use 4,000 sampling draws per chain, so ESS would be roughly four times larger. A gate failure is
  still possible; no retry would follow.

**M3.** Keep the two real fits as specified.

## Records

| Item | SHA-256 |
|:--|:--|
| `phase2_report.json` | `49ef78a974c96b3a9eef5751e494074f951f06734bfbd271917cb3e2ff37612e` |
| `phase2_tables.md` | `379bc21f962abf62a9dc68da08a2e6f09e5bcf20be290b0915484ea31a30c0c2` |
| `local/item_effects_campaign_20261202.py` | `392fbc39f99300c03c46f2cdf590ea6c0673662e828a57421695f08d01341429` |
| `local/item_effects_phase2_report_20261202.py` | `2f748d9780e80178e136df99ff9310ed300652b8381d00be653b477c8287c767` |
