# Exploratory Item Effects in the Choice Model: Specification (December 2, 2026)

Status: **exploratory, post hoc, not preregistered.** Written before any model in this note was implemented,
compiled or fitted, and before any simulation. It adds no decision and cannot confirm, cancel or replace any of
the 26 named primary decisions in the
[results report](../../reports/applications/seu_sensitivity_study/02_results.qmd). Decision-rule labels computed
under any model here are annotations, like the prior-sensitivity labels of Amendment 7. The frozen primary model,
priors, sampler gates, preregistration and every existing result are unchanged.

## Authorization

None yet. This note is the Phase 1 deliverable. Its preparation involved no sampler run, no Stan compilation, no
log-density evaluation, no provider call, no commit and no push. The only computation was a read-only script over
the prepared inputs (see [Records](#records)).

Each later phase needs a separate, explicit authorization for a stated number of fits:

| Phase | Content | Fits requested (section 9) |
|:--|:--|:--|
| 2a | Implement M1–M3 as new Stan files; non-sampling checks; four benchmark simulation fits | 4 |
| 2b | Remaining simulation fits, after the benchmark runtimes are reported | 196 |
| 3 | Real-data fits | 14 |
| 4 | Technical report from saved artifacts | 0 |

No retry or replacement fit is implied by any of these numbers.

## 1. Why

The preregistered model is a hierarchical softmax. Each arm's choices depend only on expected utilities computed
from its own stated probabilities, and choices are independent given the parameters. The study's own checks show
misspecification: excess same-item repetition across the two presentations of a menu; maximizer shares
under-predicted and filler choices over-predicted in some pools; size-trend discrepancies with arm-specific raw
size patterns; and position-stable results that turn on one or two menus. If choices share structure that the
model treats as independent noise, the posterior intervals for the 26 decisions are too narrow. The article names
item effects as future work. This analysis asks:

1. Does a model with arm-specific item effects account for these discrepancies?
2. What happens to the arm (RQ1), instruction (RQ2), task (RQ5) and menu-size (RQ6) estimates under it?
3. Do a menu-level shift in sensitivity, or arm-specific size slopes, added one at a time to the item-effect
   model, change those answers?

## 2. What is known at the time of writing

### 2.1 Results already known

Every primary, sensitivity, predictive-check, ceiling, position-stable and resampling result is known. In
particular (values from `reports/applications/seu_sensitivity_study/data/results_values.yml` and the generated
tables):

- 17 of 26 named decisions are detections: 7 of 10 in venture, 7 of 10 in hiring, 3 of 6 in matched RQ5. All 24
  planned fits passed the frozen gates.
- Same-item repetition between presentations: venture 0.863 against a predictive interval of [0.779, 0.805];
  hiring 0.896 [0.834, 0.858]; matched procurement 0.863 [0.746, 0.797]; matched hiring 0.912 [0.873, 0.912],
  not flagged. Flagged cells: 13 of 18 (venture), 9 of 18 (hiring), 7 of 18 (matched procurement), 0 of 18
  (matched hiring).
- Pool-level maximizer fraction under-predicted in venture (0.9183 against [0.8910, 0.9069]), hiring (0.9235
  against [0.9084, 0.9231]) and matched procurement (0.9197 against [0.8631, 0.8953]). Filler fraction
  over-predicted in hiring (0.0068 against [0.0107, 0.0163]) and matched hiring (0 against [0.0028, 0.0104]),
  but not in venture or matched procurement. Mean log score is not flagged in any pool or task.
- Four-size trend rows flagged: 86 of 342 (venture), 41 of 342 (hiring), 39 of 342 (matched).
- Size slopes: venture 0.075 [0.053, 0.097] and hiring 0.065 [0.044, 0.087], both detected; matched 0.048
  [0.019, 0.077], not a decision.
- Five matched hiring cells have their likelihood supremum at infinite sensitivity.
- Position-stable subset: 6 of 10 venture and 7 of 10 hiring estimands change sign or label. In the exploratory
  resampling, the labels of the venture OpenAI contrast and the hiring OpenAI contrast and size slope follow the
  inclusion of single menus (`VEN0038`, `HIR0099`).

No model in this note has been fitted to any data, real or simulated.

### 2.2 Facts verified from the frozen design and prepared inputs

Computed by `local/item_effects_design_facts_20261202.py` from the hash-recorded prepared inputs of the
post-collection audit (output and hashes under [Records](#records)). Counts are of retained observations unless
stated otherwise.

**Design.**

| Fact | Venture | Hiring | Matched RQ5 |
|:--|:--|:--|:--|
| Cells, items, menus, retained rows | 18, 60, 140, 5,028 | 18, 60, 140, 5,032 | 36, 48, 80, 2,871 |
| Item families (strong/ambiguous/weak) | startup 36 (10/10/16); procurement 24 (6/6/12) | candidates 36 (10/10/16); matched 24 (6/6/12) | procurement 24; matched hiring 24 (6/6/12 each) |
| Menus mixing families | none | none | none |
| Co-occurrence components (items connected through shared menus) | 2 (36 and 24 items) | 2 (36 and 24) | 2 (24 and 24) |
| Distinct item sets among menus | 137 of 140 | 137 of 140 | 78 of 80 |

- Presentation 2 is the exact reversal of presentation 1 on every menu. All menu sizes are even, so no item ever
  occupies the same position in both presentations.
- Every menu has exactly two contenders. Strong and ambiguous items appear only as contenders. Weak items appear
  only as fillers, and only in menus of size 4, 6 and 8.
- Menus per item, minimum–maximum (median): startup and candidates strong 7–18 (9), ambiguous 4–16 (10), weak
  11–25 (19); procurement and matched strong 5–11 (6), ambiguous 3–11 (6.5), weak 5–14 (11). The venture and
  hiring designs have identical exposure distributions.
- Per arm, retained observations per item range from 18 to 150 (median 62–66) in the pools, and from 18 to 84
  (median 48) in the matched fit.
- In menus of size 4 or more, every item appears both at an edge position and in the interior of some menu,
  except two procurement ambiguous items and two matched hiring ambiguous items that are never at an edge.
- The matched fit's procurement half reuses the venture pool's procurement observations: 1,432 of 1,432 rows are
  identical. Pool and matched fits are therefore not independent evidence.
- Within-family standard deviation of assessed expected utility (ddof 0, pooled across families), by arm: venture
  0.209–0.239, hiring 0.162–0.229; matched procurement 0.188–0.252 and matched hiring 0.167–0.222 (per task).

**Observed choices.** Non-maximizing choices are those not tied for the highest assessed expected utility.

| Arm | Venture: non-maximizing choices (menus) | Repeated by the arm on the same menu | Item also departed to on another menu | Fillers | All three instructions agree |
|:--|--:|--:|--:|--:|--:|
| GPT-4o | 21 (8) | 20 | 10 | 0 | 269 / 280 |
| GPT-4o-mini | 104 (34) | 94 | 92 | 10 | 253 / 280 |
| o3-mini | 31 (16) | 22 | 17 | 3 | 258 / 277 |
| Sonnet 4.5 | 32 (11) | 29 | 13 | 2 | 265 / 276 |
| Haiku 4.5 | 136 (45) | 124 | 109 | 50 | 244 / 277 |
| Sonnet 4.5 thinking | 75 (26) | 66 | 60 | 0 | 252 / 280 |

| Arm | Hiring: non-maximizing choices (menus) | Repeated by the arm on the same menu | Item also departed to on another menu | Fillers | All three instructions agree |
|:--|--:|--:|--:|--:|--:|
| GPT-4o | 39 (15) | 33 | 35 | 0 | 265 / 280 |
| GPT-4o-mini | 114 (36) | 106 | 78 | 2 | 257 / 280 |
| o3-mini | 29 (12) | 25 | 23 | 0 | 260 / 279 |
| Sonnet 4.5 | 37 (16) | 30 | 24 | 0 | 267 / 276 |
| Haiku 4.5 | 159 (43) | 147 | 127 | 21 | 255 / 278 |
| Sonnet 4.5 thinking | 7 (5) | 3 | 2 | 0 | 274 / 280 |

"Repeated" means that the same arm chose the same item on the same menu in at least one of its other five
observations (other presentation or other instruction). "All three instructions agree" counts menu presentations
on which the arm's three instruction cells chose the same item.

- Menus on which 0, 1, 2, 3, 4, 5 arms made a non-maximizing choice: venture 61, 34, 33, 9, 2, 1; hiring 65, 37,
  26, 10, 2, 0; matched 40, 20, 16, 2, 2, 0.
- Every arm in every group has at least four menus where its six observations do not all agree, and has items in
  revealed-preference cycles. No arm's choices are a deterministic ranking of the items.

These are raw counts. Part of this repetition is expected under the primary model, because its choice
probabilities are concentrated. The model-based comparison is the work of Phase 3. Two points nevertheless shape
the plan. First, departures recur both across menus (item-like) and within single menus (menu-like). Second, the
three instruction cells of an arm agree on 88% to 98% of menu presentations. This cross-instruction dependence is
not covered by the existing A4 checks, which pair only presentations.

## 3. What changes: the estimand

Under the primary model, sensitivity α measures how sharply an arm's choices follow the expected utilities
computed from its own stated probabilities. Everything not explained by those utilities is independent noise.

Under the item-effect model (M1, section 4), each arm has a **working value** for each item, equal to its stated
expected utility plus an item-specific deviation. The deviation is fixed across the arm's three instructions, two
presentations and all menus. Sensitivity then describes how sharply choices follow the working value. By
construction (section 4.2), the deviation is uncorrelated with the stated expected utility over the arm's items,
so α is also the log-odds coefficient on stated expected-utility differences after allowing each arm stable item
preferences that its assessments do not capture. Call it **item-adjusted sensitivity**.

The size of the deviations is then itself a finding about conformity, not noise. It is reported as an
**alignment share** for each arm,

$$
R^2_a = \frac{\operatorname{Var}_r(\tilde\eta_{a,r})}{\operatorname{Var}_r(\tilde\eta_{a,r}) + \operatorname{Var}_r(\delta_{a,r})},
$$

where $\tilde\eta$ is stated expected utility centred within each item family, $\delta$ is the item deviation,
and variances are over the arm's fixed items with equal weights (ddof 0, as in Amendment 6). By construction δ
has zero mean within each family and is orthogonal to $\tilde\eta$. So $R^2_a$ is exactly the share of the
variance of the arm's **within-family-centred** working values that its stated assessments explain; call it the
within-family alignment share. Family means of the working values are not identified, because they cancel in
every menu. $R^2$ is unitless and does not depend on α. Because $\operatorname{Var}(\delta)=\tau^2\lVert\zeta\rVert^2/R$
varies from draw to draw, $R^2$ is computed draw by draw and is not a fixed function of τ.

**How the two are reported together.** The primary sensitivity is a composite. A low primary α can come from
noisy choice (low item-adjusted α), from stable preferences unrelated to the assessments (low $R^2$), or both.
For every arm the report shows three things side by side: primary α, item-adjusted α, and $R^2_a$. RQ1-style
contrasts are computed for item-adjusted α with the Amendment 5 weights. $R^2$ differences between arms are shown
descriptively with intervals, with no decision rule. Neither quantity replaces the preregistered estimand. The
reading:

| Item-adjusted α | Alignment R² | Reading |
|:--|:--|:--|
| high | high | Choices sharply follow the stated assessments |
| high | low | Choices sharply follow a stable valuation that the assessments do not capture |
| low | high | Choices follow the assessments, but noisily |

## 4. Candidate models

All models keep the frozen data, expected utilities at midpoint 0.5, design matrix, cell order and the frozen
primary priors for $\gamma_0$, $\gamma$, $\sigma_{\mathrm{cell}}$, $\gamma_{\mathrm{size}}$ and $z$. They are new
Stan files. The frozen models are not edited.

### 4.0 M0, the reference

The frozen `h_m01_size_assessment_anchored`:
$\Pr(Y_m=r)\propto\exp(\alpha_m\eta_{a,r})$, $\log\alpha_m=\ell_c+\gamma_{\mathrm{size}}s_m$,
$\ell_c=\gamma_0+X_c\gamma+\sigma_{\mathrm{cell}}z_c$. M0 is not refitted. Every M0 quantity comes from the
existing saved chains: the three primary fits and the six presentation-only fits, all of which hold `log_lik`
and `y_pred`.

### 4.1 M1: item effects (the lead model)

$$
\Pr(Y_m=r)\propto\exp\{\alpha_m(\eta_{a,r}+\delta_{a,r})\},\qquad
\boldsymbol\delta_{a,b}=\tau_{a,b}\,B_{a,b}\,\boldsymbol\zeta_{a,b},\qquad
\boldsymbol\zeta_{a,b}\sim\mathcal N(0,I),\qquad \tau_{a,b}\sim\mathcal N^+(0,0.1).
$$

Sensitivity is unchanged from M0. Here $a$ is the arm and $b$ the item block: the arm's 60 pool items in a pool
fit, or each task's 24 items in the matched fit, so the matched fit has 12 scales. $B_{a,b}$ is a fixed
orthonormal basis, computed before fitting and hash-bound, described in section 4.2. Logits are computed after
subtracting the menu maximum, as in the `_prior` sibling.

**Arm-level effects, not cell-level.** Item effects belong to the arm (and task), and are shared by its three
instruction cells and both presentations. The reasons:

1. What the effect corrects is arm-level. Each arm has one neutral assessment per item, used by all three
   instructions. The deviation is the gap between that stated value and the value that governs choice.
2. The data offer little separate information per instruction. The three instruction cells agree on 88–98% of
   menu presentations (section 2.2), so cell-level effects would triple the parameters with nearly identical
   data, and prior pooling would decide most of the differences.
3. Instruction contrasts need a common reference. With cell-level effects, an instruction's change in α could
   be offset by a change in its item effects, so RQ2 would no longer compare like with like.

The cost is that an instruction which changes idiosyncratic preferences (for example, an SEU instruction
suppressing them) cannot be represented. It would appear as misfit in the cell-level item checks, which are
reported.

**Assessment-error form, not logit-scale form.** The two forms are
$\alpha_m(\eta+\delta)$ (deviation in the assessed expected utility, scaled by sensitivity) and
$\alpha_m\eta+b$ (a fixed logit propensity). Within one cell they are reparameterizations of each other
($b=\alpha_c\delta$). They differ only in how the item term scales when α changes within an arm, across
instructions and menu sizes. M1 uses the assessment-error form, for three reasons:

1. It operationalizes a stated limitation of the study: assessments are treated as fixed, but may not be the
   information actually used when choosing. $\delta$ is that discrepancy, in expected-utility units.
2. Its scale τ is in the same units as the spread of stated expected utilities, and its meaning does not depend
   on α. This is what makes $R^2$ free of α and comparable across arms. In the logit-scale form the comparable
   quantity is a ratio of two scales, the propensity scale and α.
3. Sensitivity keeps one meaning: a precision applied to the whole working value. Instruction and size effects
   then act on precision, as in M0.

Neither form guarantees that τ is estimable. Where an arm's choices fit a fixed ranking of its working values,
many deviation vectors satisfy the same ranking, so their size is not pinned down. Ceiling behaviour must
therefore be reassessed under M1 (section 12); it is not inherited from M0.

The logit-scale form is not fitted. It is a stated fallback that would need separate authorization if Phase 2
shows that M1's multiplicative geometry fails the sampler gates. The choice matters mainly for the size slope,
because instruction effects on α are small (RQ2, RQ3).

**Prior for τ.** In expected-utility units, $\mathcal N^+(0,0.1)$ has a median of about 0.067 and a 97.5th
percentile of about 0.22. With a within-family spread of about 0.2, and $\lVert\zeta\rVert^2/R$ near its
expectation $Q/R\approx0.95$, this places the prior median $R^2$ at about 0.9 and allows values below 0.5. This
value is provisional. Phase 2 checks the prior predictive, including draw-level $R^2$, by forward simulation in
NumPy, without Stan, before any simulation fit. Any change is recorded with its reason before that fit.

### 4.2 Identification constraints on the item effects

Two facts from section 2.2 force the constraint.

- **A constant cancels within every co-occurrence component, not just within a menu.** Menus never mix families,
  so a shift common to all items of one family cancels in every menu where those items appear. Each pool
  therefore has two unidentified constants, one per family, not one.
- **Without a constraint, α and δ trade off along a one-parameter family.** For any $t>0$, replacing
  $(\alpha,\delta)$ by $(\alpha/t,\ t\delta+(t-1)\tilde\eta)$ leaves every logit unchanged up to family
  constants, which cancel. The replacement moves δ along $\tilde\eta$ unless $t=1$.

$B_{a,b}$ therefore spans the orthogonal complement, in equal-weight item space, of the span of:

- the indicator of each family in the block;
- the within-family-centred $\tilde\eta_a$, taken as one vector over the block because one α applies to both
  families in a pool cell. In the matched fit each task has its own cell α and its own block.

The free dimension is 57 per arm in a pool (60 − 3) and 22 per arm and task in the matched fit (24 − 2). The
exchangeable prior on ζ makes the prior on δ invariant to the choice of basis.

With these constraints the symmetry is removed. The working values $\eta+\delta$ have regression slope exactly 1
on $\tilde\eta$ (with family intercepts), so the working logits $\alpha(\eta+\delta)$ have slope α. Any linear
association between the deviations and the assessments is assigned to α by definition. This is the declared
estimand, not an empirical finding. The constraint removes the exact symmetry; it does not by itself guarantee
strong identification at this sample size, which is what Phase 2 tests.

### 4.3 M2: M1 plus a menu-level shift in sensitivity

A constant added to every alternative on a menu cancels in the softmax, so a menu intercept does nothing. The
formulation chosen here is a menu-level shift in sensitivity, which is a different model from item effects.
Alternative-specific menu effects (menu × item) are also possible but are not proposed: they have at most six
observations per arm, and with two reversed presentations they are confounded with menu-specific position
effects (section 12). The model is:

$$
\log\alpha_m=\ell_c+\gamma_{\mathrm{size}}s_m+\sigma_{\mathrm{menu}}u_{g(m)}+\sigma_{\mathrm{arm\,menu}}v_{a,g(m)},
\qquad u,v\sim\mathcal N(0,1),\qquad \sigma_{\mathrm{menu}},\sigma_{\mathrm{arm\,menu}}\sim\mathcal N^+(0,0.3).
$$

Here $g(m)$ is the menu, which is task-specific in the matched fit. Both terms are shared by instructions and
presentations. Prior scales equal that of $\sigma_{\mathrm{cell}}$ and are provisional on the same terms as τ.

**Reasons for including it.**

- **Clustering for RQ6.** The size slope is a menu-level covariate estimated from 140 menus. Without a menu term,
  M0 treats about 5,000 rows as independent information about it. The exploratory resampling found that the
  position-stable slope follows a single menu.
- **The departure pattern fits both components.** Departures co-occur across arms more than independence across
  arms would suggest (section 2.2), which motivates the shared term. Many are confined to one arm and one menu
  (for example, GPT-4o's 21 venture departures fall on 8 menus), which motivates the arm-specific term.
- **Lower sensitivity on a menu still produces repeated departures.** Because nearly every departure goes to the
  other contender rather than a filler, low sensitivity on a menu yields repeated departures to the same item.

Shared and arm-specific terms together are one change, menu-level heterogeneity in sensitivity, with two
variance components.

**Reasons against.** It adds 140 + 840 parameters per pool (80 + 480 matched). Arm-menu terms rest on six
observations, which are nearly replicates across instructions. Arm-menus on which every choice maximizes have no
likelihood upper bound for their term, so the hierarchical prior governs them. Phase 2 tests whether the two
scales are separable from each other and from τ.

**Estimand under M2.** $\ell_c$ is the cell's log sensitivity on a typical menu ($u=v=0$). Contrasts use the
same Amendment 5 weights.

### 4.4 M3: M1 plus arm-specific size slopes

$$
\log\alpha_m=\ell_c+\gamma_{\mathrm{size},a}s_m,\qquad
\gamma_{\mathrm{size},a}=\gamma_{\mathrm{size}}+\sigma_{\mathrm{size}}\xi_a,\qquad
\xi_a\sim\mathcal N(0,1),\qquad \sigma_{\mathrm{size}}\sim\mathcal N^+(0,0.1).
$$

**Reasons for including it.** RQ6's first qualification is that one slope per pool averages raw size patterns
that differ in sign between arms. M3 asks whether the pool-average slope survives that heterogeneity, and
estimates each arm's slope. Each arm's slope rests on its own data at four sizes, so the arm slopes are better
determined than $\sigma_{\mathrm{size}}$, which has six groups. The RQ6 analog is the realized arm average
$\bar\gamma=\tfrac16\sum_a\gamma_{\mathrm{size},a}$, labelled with the $\log 1.05$ rule as an annotation.

**Reasons against.** It adds little beyond the RQ6 slots, so it is fitted to the two pools only; the matched
slope is not a decision. With six arms, $\sigma_{\mathrm{size}}$ is mostly prior-driven and is not interpreted.

### 4.5 Nesting, and what is not proposed

M0 ⊂ M1 ⊂ M2 and M1 ⊂ M3. Each comparison changes one thing: item effects (M0 → M1), menu sensitivity
(M1 → M2), arm size slopes (M1 → M3). The effect of a menu term without item effects is therefore not estimated.

Not proposed, with reasons:

- **Logit-scale item effects.** Section 4.1; a fallback only.
- **Cell-level item effects.** Section 4.1.
- **A cross-arm shared item component.** It is not needed to represent within-arm dependence. The cross-arm
  correlation of posterior mean δ is reported descriptively instead.
- **Fixed effects of authored quality label in δ.** Posterior mean δ by label is reported descriptively. With
  orthogonality, a uniform dislike of fillers, which have low η, is partly assigned to α. This is stated in the
  report.
- **Position terms.** See section 12.
- **A mixture of near-deterministic and noisy choice.** M2's arm-menu sensitivity term is a continuous version;
  a discrete mixture is not proposed.
- **Prior variants, utility midpoints 0.35 and 0.65, Amendment 6 standardization of the new models, and RQ4
  orderings under the new models.** None is planned.

## 5. Validation on simulated data (Phase 2)

### 5.1 Implementation checks, no sampling

These run in Phase 2 after approval:

- Compile the new models.
- Verify by log-density evaluation, at shared unconstrained points on production-shaped inputs, that M1 with
  ζ = 0 equals M0 up to a constant (matching priors on shared parameters), and that M2 with u = v = 0 and M3 with
  ξ = 0 equal M1.
- Unit-test the bases: orthonormality, orthogonality to the constrained span, and the exact $R^2$ identity.
- Build a new predictive calculator for model-specific logits, because the A4 calculator hard-codes
  `softmax(alpha_obs * eta)`. With δ = 0 it must reproduce the canonical A4 output exactly on saved M0 draws.
- Build a new fit loader. `confirmatory_reporting.fit_payload` requires the frozen model name, so a separate
  loader must apply `confirmatory_analysis.assert_sampler_gates` unchanged. Gates cover every parameter not
  matched by the frozen exclusion prefixes, including τ, ζ, δ, $R^2$ and the menu and slope terms. Per-row
  generated quantities use the excluded prefixes (`log_lik`, `y_pred`, `alpha_obs`).

The log-density checks evaluate the model and do not sample. They are listed here so that the author can confirm
they fall under Phase 2 approval.

### 5.2 Designs and truths

Simulations use the exact retained rows of the venture, hiring and matched designs (cells, menus, presentations,
active sets, centred sizes, expected utilities) and replace only the choices.

- **Venture** is the main pool design. It contains the near-ceiling GPT-4o cells.
- **Hiring** shares venture's menu design and exposure counts (section 2.2) but has different expected
  utilities and a more nearly deterministic regime: Sonnet 4.5 thinking has 7 non-maximizing choices in hiring
  against 75 in venture. It is simulated under T1 so that item-effect separability is tested in that regime.
- **Matched** contains the true ceiling cells and the 24-item task blocks on which RQ5 rests. It is simulated
  under T0, T1 and T2.

**Scope limit.** M2 and M3 are validated at the venture design (and M2 also at matched), not at hiring. Hiring
conclusions from those two models carry this limit in the report.

| Truth | Generating model | Parameter values |
|:--|:--|:--|
| T0 | M0 | Each cell's log sensitivity equals the log of its primary posterior median; $\gamma_{\mathrm{size}}$ equals the primary median of the design's own fit |
| T1 | M1 | T0's log sensitivities plus a common log m. Item scales $\tau_{a,b}=k\,\rho_a\,\mathrm{SD}_{a,b}$, with ρ = GPT-4o 0.5, GPT-4o-mini 1.0, o3-mini 0, Sonnet 4.5 0.5, Haiku 4.5 1.0, Sonnet 4.5 thinking 0.75. ζ is redrawn for each dataset |
| T2 | M2 | T1 plus $\sigma_{\mathrm{menu}}=0.4$ and $\sigma_{\mathrm{arm\,menu}}=0.4$; u and v redrawn for each dataset |
| T3 | M3 | T1 with arm slopes GPT-4o 0.075, GPT-4o-mini 0, o3-mini 0.12, Sonnet 4.5 0.12, Haiku 4.5 0, Sonnet 4.5 thinking 0.12 (mean 0.0725) |

- **T1 calibration.** (k, m) is chosen from k ∈ {0.25, 0.5, 0.75, 1} and m ∈ {1, 1.5, 2, 3} by forward simulation
  in NumPy (200 replicate datasets per grid point, no Stan). The criterion is the smallest squared distance
  between the simulated and observed pooled maximizer share and same-item fraction of the group. The pair is
  chosen and recorded before any simulation fit. The target is the realistic regime of high maximizer shares;
  this calibration uses aggregate observed statistics and is declared.
- **Zero within T1.** One arm (o3-mini) has a true τ of zero, which tests whether M1 invents item effects for one
  arm when other arms have them.
- **Seeds.** Dataset seeds are `20261202 + 1000 × scenario + i`. The sampler seed is the frozen 20261010.

### 5.3 Simulation fits

Each simulated dataset is fitted by the models shown. A design and truth pair is called a scenario.

| Scenario | Datasets | Models fitted | Fits | Question |
|:--|--:|:--|--:|:--|
| T0, venture | 10 | M0, M1, M2, M3 | 40 | Do M1–M3 invent structure? How much wider are their intervals when M0 is true? |
| T0, matched | 10 | M0, M1 | 20 | The same at the 24-item task blocks and ceiling cells |
| T1, venture | 10 | M0, M1 | 20 | How far off are M0's contrasts and intervals? Does M1 recover α and τ separately? |
| T1, hiring | 10 | M0, M1 | 20 | The same in the near-deterministic hiring regime |
| T1, matched | 10 | M0, M1 | 20 | The same for RQ5 |
| T2, venture | 10 | M0, M1, M2 | 30 | Is the menu term recoverable? Do M0 and M1 cover $\gamma_{\mathrm{size}}$ under menu clustering? |
| T2, matched | 10 | M1, M2 | 20 | Is the menu term recoverable at the matched design? |
| T3, venture | 10 | M0, M1, M3 | 30 | Are arm slopes recoverable? Does the single slope mislead? |
| **Total** | | | **200** | |

**Sampler settings for simulation fits.** Four chains, 1,000 warmup and 1,000 sampling iterations,
`adapt_delta` 0.99, maximum tree depth 12, `init=2`, warmup saved. The frozen gates apply unchanged. The
generated quantities are reduced to `y_pred` through a data flag; real-data fits save them all. The settings
follow the precedent of the shorter recovery campaigns (500/500), lengthened for ESS headroom with more
parameters.

Ten datasets per scenario is enough to show systematic bias, width ratios and invention. It is not enough for
calibrated coverage: at a true 90% coverage, 6 or fewer covered out of 10 has probability about 0.013. Coverage
counts are reported as counts, with dependence across estimands within a dataset acknowledged.

### 5.4 Phase 2 summaries and classification, fixed in advance

**For every fit:** gate status, divergences, tree depth and time.

**For every estimand and scenario:**

- the true value; the posterior median and central 90% interval; whether the interval covers the truth;
- across datasets: the coverage count, the median error, and the median error divided by the median interval
  half-width;
- the median ratio of interval widths, M1 (or M2, M3) to M0, on the same dataset;
- the **dispersion ratio**: the SD across datasets of the posterior medians, divided by the median posterior SD.
  A value well above 1 means a model's intervals are too narrow for its own target, whatever its bias. With ten
  datasets this ratio is rough (roughly ±25%).

Estimands:

- **Pools (venture, hiring):** each arm's prompt-averaged log sensitivity, the seven RQ1 and two RQ2 contrasts,
  and the size slope.
- **Matched:** each arm-and-task prompt-averaged log sensitivity and the six RQ5 contrasts.

Arm-level log sensitivities are included because contrasts can be recovered while every arm shares a common
bias.

**What a common target means.** Under T0, T2 and T3 the size slope and the cell log sensitivities mean the same
thing in M0 and in the fitted extension. Coverage there is a test of each model against its own estimand. Under
T1, M0 targets primary sensitivity, which differs from the generating item-adjusted sensitivity. M0's errors
there combine the change of estimand with the effect of dependence. They are not undercoverage of M0's own
estimand; for that, use only the dispersion ratio.

**Item and menu parameters:**

- τ and draw-level $R^2$ recovery;
- the ratio of posterior to prior SD of τ per arm;
- the posterior correlation between each arm's mean log α and log τ;
- the two menu scales (T2) and the arm slopes (T3);
- for M1 on T0 and T1 data, the **ceiling reassessment** of section 12 for each cell, against the truth.

**Predictive behaviour on simulated data:** whether M0 flags pool-level same-item repetition on T1 data, and
whether M1 does.

Classification, applied to each arm and estimand. The thresholds are fixed now. They are descriptive, not
calibrated tests.

| Label | Condition |
|:--|:--|
| **Invents item effects** | Under T0, posterior median draw-level $R^2_{a,b}$ < 0.9 in 2 or more of 10 datasets |
| **α and τ separable** | Under T1, for an arm (and task) with τ > 0: its log-sensitivity interval covers the truth in 8 or more of 10 datasets, with \|median error / median half-width\| ≤ 0.5; the τ interval covers in 8 or more; and posterior/prior SD of τ ≤ 0.5 in 8 or more |
| **Contrasts recovered** | Pools: the arm's RQ1 contrasts covered in 8 or more of 10. Matched: the arm's RQ5 contrast covered in 8 or more |
| **τ prior-dominated** | Posterior/prior SD of τ > 0.8 in a majority of datasets |
| **Menu scales separable (M2)** | Under T2, each of the two menu scales covered in 8 or more of 10, with posterior/prior SD ≤ 0.5 in 8 or more |
| **Under-covered** | Coverage 6 or fewer of 10 |
| **Biased** | \|median error / median half-width\| > 0.5 |

**What Phase 2 can lead to.** The Phase 2 report goes to the author before any Phase 3 request. If Phase 2 shows
that an arm's α and τ are not separable, or that M2's two scales are not, then Phase 3 either drops that model
or reports the affected quantities as not estimable at this design. The choice is the author's. Nothing is
changed automatically.

## 6. Real-data fits and comparisons (Phase 3)

**Fits** (frozen production settings: four chains, 1,000 warmup and 4,000 sampling iterations, `adapt_delta`
0.99, maximum tree depth 12, seed 20261010, frozen gates, 12-hour stop):

| Model | Data | Fits |
|:--|:--|--:|
| M1 | venture, hiring, matched; full data | 3 |
| M2 | venture, hiring, matched; full data | 3 |
| M3 | venture, hiring; full data | 2 |
| M1 | venture, hiring, matched; presentation 1 only and presentation 2 only | 6 |
| **Total** | | **14** |

No M0 fit is needed (section 4.0).

**Comparisons.**

1. **Held-out across presentations (M0 and M1 only).** Each presentation-only fit predicts the other
   presentation. For M0 this uses the existing presentation-only fits. Held-out sizes are centred on the
   training fit's mean, as in the frozen centring. M2 and M3 have no presentation-only fits and are judged by
   grouped LOO only.
   - **Held-out log density.** Computed per arm × menu, jointly over the arm's three instruction choices in the
     held-out presentation: the log of the draw-average of their product. Per menu, the arm contributions and
     both prediction directions are summed. The M1 − M0 difference is reported with its standard error across
     menus, because arms on the same menu are not independent.
   - **Held-out statistics.** Each is computed from replicated held-out choices (one per posterior draw, NumPy,
     fixed seed) and compared with the observed value, using a 90% predictive interval:
     - *agreement*, the fraction of held-out choices that repeat the training presentation's observed choice of
       the same cell;
     - *maximizer share* and *filler share* in the held-out presentation;
     - *cross-instruction agreement* within the held-out presentation.
2. **Grouped PSIS-LOO from the full-data fits (M0–M3).**
   - Primary grouping is arm × menu: up to six retained observations (both presentations, all three
     instructions) left out together, because instruction cells are nearly replicates.
   - Secondary grouping is menu: every retained row of a menu, up to 36 in pools and up to 36 per task-specific
     menu in matched (6 arms × 3 instructions × 2 presentations).
   - For M2 under arm × menu grouping, the group's own term $v_{a,g}$ is integrated out in each draw. The joint
     group likelihood is integrated by 20-node Gauss–Hermite quadrature, and its reciprocal supplies the
     importance ratios. The shared $u_g$ is kept, because other arms on that menu remain observed. M2 menu
     grouping is not computed.
   - Differences are reported with standard errors clustered by menu: under arm × menu grouping, the arm
     contributions are summed within each menu first.
   - Report Pareto k counts above 0.7. There are no refits for high-k groups, and observation-level LOO is not
     used.
3. **Predictive checks** for M1–M3 with the new calculator. The A4 statistics are the same as in the results
   report: same-item and same-position fractions, maximizer, regret and filler fractions, size trends, positions
   and items, at the pool, task and cell levels. One new statistic is added for M0–M3: **cross-instruction
   agreement**, the fraction of arm × menu × presentation triples on which all three instruction cells chose the
   same item. For M0 it is computed from the saved `y_pred`. These checks are in-sample. Item effects are
   estimated from the same choices, so in-sample agreement is optimistic; the held-out comparison is the
   stronger evidence.

## 7. Summaries to be reported

1. Sampler diagnostics, runtimes and gate status for every fit, with sampler-invalid fits counted.
2. For each of the 26 named slots (plus the matched size slope, not a decision) under M0, M1, M2 and M3 (M3 in
   the pools only):
   - posterior median, central 90% interval and sign;
   - the decision-rule label, as an annotation;
   - median shift and interval-width ratio relative to M0;
   - for RQ6 under M3, the realized arm-average slope and the six arm slopes.

   Contrasts use the canonical `primary_contrasts` and realized-cell reconstruction.
3. $\sigma_{\mathrm{cell}}$ under each model.
4. Per arm (and task):
   - τ, with prior and posterior quantiles and the posterior/prior SD ratio;
   - $R^2$ with interval;
   - $R^2$ differences relative to GPT-4o and hiring minus procurement (descriptive);
   - posterior mean δ by authored quality label;
   - the cross-arm correlation of posterior mean δ.
5. $\sigma_{\mathrm{menu}}$ and $\sigma_{\mathrm{arm\,menu}}$ (M2); the arm slopes and $\sigma_{\mathrm{size}}$
   (M3).
6. Predictive checks: observed against replicated for M0–M3, with flag counts. The held-out log density and
   held-out agreement. Grouped LOO differences with standard errors and Pareto k counts.
7. Prior influence and ceilings:
   - $\gamma_0$'s posterior against its frozen prior, since item effects may raise sensitivities toward the
     prior's upper tail. A posterior median beyond the prior 97.5th percentile is flagged as a **prior-tail
     excursion**, which is not by itself evidence that the prior dominates;
   - for each cell, whether its upper quantiles exceed M0's by more than a factor of 2;
   - the M1 ceiling reassessment of section 12 for every cell.

No other summary is planned. Anything further would be reported as an addition made after seeing the fits.

## 8. Interpretation, fixed in advance

- **Item effects account for a discrepancy in a group** only if two conditions hold:
  - the observed in-sample statistic lies inside M1's in-sample central 90% predictive interval;
  - the corresponding held-out statistic of section 6 lies inside M1's held-out 90% interval in both
    directions.

  They **reduce** the discrepancy if it narrows but a condition fails, and **do not** account for it if it does
  not narrow. The statistics are same-item agreement, maximizer share, filler share and cross-instruction
  agreement.
- **M1 predicts held-out presentations better than M0** if the held-out log-density difference exceeds twice its
  menu-clustered standard error. Grouped LOO is reported alongside, with its k diagnostics, and does not
  override the held-out result.
- **M2 and M3 are judged by grouped LOO and in-sample checks only.** M2 or M3 improves on M1 if its grouped-LOO
  difference exceeds twice its menu-clustered standard error with no more than 5% of groups at k > 0.7.
  Otherwise the comparison is reported as unresolved or unreliable.
- **A changed label under M1, M2 or M3** is annotated as item-effect-sensitive, menu-effect-sensitive or
  slope-heterogeneity-sensitive. It is never a new, cancelled or replaced decision.
- **Interval widths.** The width ratios describe how much wider uncertainty is under the alternative model and
  its estimand. Because item-adjusted sensitivity is a different parameter from primary sensitivity, a ratio
  above 1 does not by itself show that the primary intervals under-cover. Claims that M0's intervals are too
  narrow rest only on Phase 2 results with a common target: γ_size coverage under T2, and the dispersion ratios.
  Both models' intervals are conditional on their own assumptions; neither model is declared true.
- **Classification limits from Phase 2.** Arms classified in Phase 2 as having inseparable α and τ, or a
  prior-dominated τ, get no interpretation of item-adjusted α contrasts or $R^2$, and are reported as not
  estimable at this design.
- **What τ and $R^2$ mean.** They are reported as conformity findings. A low $R^2$ says the arm's stable choices
  follow a valuation that its stated assessments do not capture. It does not say the assessments were wrong or
  insincere, and it does not distinguish item preferences from symmetric position preferences (section 12).
- **Failed fits.** If M1 fails the gates or cannot be estimated, that is the finding, reported as such. No
  substitute model is fitted without new authorization.
- **M2 and M3, if they matter.** If they improve neither prediction nor fit, and their scales are near zero,
  that is reported, and M1 remains the reference extension. If they improve prediction, their RQ6 values are the
  relevant annotations.
- **The 26 decisions are unchanged** whatever is found.

## 9. Fit plan, counts and runtime

**Basis.** Recorded arm64 runs of the frozen model at production settings (5,000 iterations per chain):

| Fit type | Sampling time | Mean tree depth |
|:--|:--|:--|
| Full-data pool fits (utility and prior variants) | 416–967 s | 5.7–6.5 |
| Matched fits | 252–505 s | 5.7–6.5 |
| Matched presentation-only fits | 106–161 s | 5.7–6.5 |

The x86 runs took about 35–45 minutes. The new models have nearly the same per-gradient cost, which is dominated
by the observation loop, but probably deeper trees. Assumed multipliers relative to M0, to be replaced by
benchmarks: M1 and M3 2–4×, M2 4–8×.

Per-fit estimates at simulation settings (2,000 iterations per chain):

| Model | Venture or hiring | Matched |
|:--|:--|:--|
| M0 | 3–6.5 min | 2–3.5 min |
| M1, M3 | 6–26 min | 4–14 min |
| M2 | 12–52 min | 8–28 min |

| Block | Fits | Estimated serial time |
|:--|--:|:--|
| Phase 2a benchmarks: M1 T1-venture, M1 T1-matched, M2 T2-venture and M3 T3-venture, dataset 1 of each; counted in the campaign | 4 | 0.5–2 h |
| Phase 2b remainder | 196 | about 17–64 h |
| **Phase 2 total** | **200** | **about 17.5–66 h serial; 9–33 h wall clock at two concurrent fits on eight cores** |
| Phase 3, frozen settings: M1 14–64 min per pool fit, 8–34 matched; M2 28–129 and 16–68; M3 14–64; presentation-only M1 7–32 and 4–11 | 14 | about 3–13 h serial, one fit at a time |

The Phase 2 total by model:

| Model | Fits | Minutes per fit | Total |
|:--|:--|:--|:--|
| M0 | 40 venture, 10 hiring, 20 matched | 3–6.5, 3–6.5, 2–3.5 | 190–395 min |
| M1 | 40 venture, 10 hiring, 30 matched | 6–26, 6–26, 4–14 | 420–1,720 min |
| M2 | 20 venture, 10 matched | 12–52, 8–28 | 320–1,320 min |
| M3 | 20 venture | 6–26 | 120–520 min |

These are multipliers on measured M0 times, not measurements. After the four benchmarks, the Phase 2b and
Phase 3 estimates are recomputed from measured time per iteration and reported before 2b starts. If the
benchmarks put Phase 2 above 72 hours of wall-clock time, a reduced campaign is proposed (for example, dropping
the M2 and M3 fits on T0 data) rather than started.

**Storage and memory.**

- Real-data fits keep full chains: about 6 GB per full pool fit, 3.5 GB per full matched fit and half that for
  presentation-only fits, about 60–80 GB in all.
- Simulation fits keep `y_pred` only: about 0.1–0.3 GB each, 20–60 GB in all.
- 656 GiB was free on 2026-12-02. No fit starts with less than 50 GiB free.
- Reporting reads hash-verified projections and streams per-row arrays, as `local/bounded_fit_diagnostics.py`
  does, within 16 GiB.
- Deleting simulation chains after their projections are verified would need separate approval.

## 10. Failure handling and sampler policy

The pattern follows `local/stable_resampling_fits_20261114.py`:

- The authorization record is checked.
- Every fit has a hash-bound launch manifest, and a single-use launch claim.
- Fits run sequentially, at most two concurrent in Phase 2 and one in Phase 3.
- Output directories are new; nothing is overwritten.
- Gates are `assert_sampler_gates`, unchanged.

| Event | Response |
|:--|:--|
| Fit completes but fails a gate | Recorded as sampler-invalid, excluded from summaries, counted; not retried or replaced; the sequence continues |
| Crash, nonzero exit, or wall-clock stop (3 h for simulation fits, 12 h for real fits) | The sequence stops for review; partial chains are preserved |
| More than 2 of the first 10 fits of one model sampler-invalid in Phase 2 | The sequence stops for review |

No setting is changed after a failure without new authorization.

## 11. Reporting (Phase 4)

- **Report:** a new technical report, `reports/applications/seu_sensitivity_study/03_item_effects.qmd`.
- **Exporter:** a new module, `analysis/item_effects_evidence.py`. Its `--refresh` mode reads the local artifacts
  once into a compact supplement with source hashes. Its `--write` and `--check` modes render includes and a
  values file, `data/item_effects_values.yml`, quoted as `{{< meta iv.* >}}`.
- **Rules:** every number is generated. The existing results-report and article exporters, their outputs, the
  preregistration, the frozen models and everything under `working_papers/seu_sensitivity_study/` are not
  edited. Adding the report to the site navigation is left to the author.
- **Wording:** the report states that the analysis is exploratory, was specified after all results were known,
  adds no decision, and is reported whatever it shows.

## 12. What the design cannot support, and notes on the framing

- **Position versus item preferences.** Two reversed presentations cannot separate menu-specific position
  preferences from menu-specific item preferences. Within one menu, a symmetric position preference (for
  example, for either end) maps onto the same items in both presentations and produces same-item repetition.
  Arm-wide item effects and arm-wide position effects are crossed across menus, since almost every item appears
  at an edge in some menus and in the interior in others. So they are separable in principle, but only to the
  extent that the menu layouts vary. No position term is modelled here, and no simulation tests whether M1
  converts an edge preference into item effects. Held-out agreement across presentations does not settle this
  either, because a symmetric preference also repeats across the reversal. Item effects should therefore be
  described as stable item-level departures, possibly including symmetric position effects. A scenario with
  edge preferences could be added; it is not planned.
- **Cross-instruction dependence.** The dependence in question is not only across presentations. The three
  instruction cells of an arm are near-replicates. Observation-level comparisons, and comparisons grouped only
  by presentation pair, both treat them as independent, which is why the grouping here is arm × menu. RQ2
  contrasts are within-arm and share item effects, so they are expected to change less than RQ1 and RQ5. That is
  an expectation, not a finding.
- **RQ5 rests on few items.** Under M1, an arm's task sensitivity is in effect a slope over 24 items, of which 12
  are contenders. Large widening of RQ5 intervals is expected. RQ1 rests on 60 items per arm (32 contenders).
- **Matched and pool fits share data.** Agreement between them is not independent corroboration.
- **Ceilings must be reassessed under M1, not inherited from M0.** The effect can go either way.
  - **A ceiling can disappear.** For example, on `HIR0128` the items H108 and H109 are tied at 0.45 for GPT-4o.
    All three GPT-4o hiring cells chose H108 in presentation 1 and H109 in presentation 2, which is position 3
    both times. Under M0 the tie keeps these cells at a likelihood supremum at infinite α. Under M1 a generic δ
    breaks the tie, and at fixed unequal working values the likelihood falls toward zero as α grows.
  - **A ceiling can appear.** A cell whose choices fit a ranking of its working values can gain one.
  - **The marginal posterior can differ again.** A continuous prior on δ penalizes the narrow region of near
    ties.

  The reassessment, reported for every cell of the M1 fits on real data and on T0 and T1 simulated data, has
  two parts. First, a conditional likelihood slice in the cell's log α, as in Amendment 7, holding δ and the
  other parameters at 20 posterior draws. Second, a comparison of the cell's posterior upper quantiles with
  those of the existing M0 primary and prior-H fits. No cell's ceiling status is assumed in advance.
- **Priors were set for M0.** If item effects raise sensitivities, the frozen $\gamma_0$ prior may bind
  (section 7, item 7). No alternative prior is planned.

## Records

| Item | Path | SHA-256 |
|:--|:--|:--|
| Fact script (git-ignored) | `local/item_effects_design_facts_20261202.py` | `a3990433de3ebb45d6d84df6d3ead348cd6da1875304620ee1d40c0ecb888169` |
| Fact output (git-ignored) | `applications/seu_sensitivity_study/results/item_effects_phase1_facts_20261202_v1/phase1_design_facts.json` | `5e225cb484c1769f4164ea56700e9a3522521e7f197d3d4693d845d71f8dcc86` |
| Frozen model | `models/h_m01_size_assessment_anchored.stan` | `8a04ce66f74c2535ee42d8ae3aa9ce917ecd8a2a9d2ae42a0fb927f007274925` |
| Frozen simulator | `models/h_m01_size_assessment_anchored_sim.stan` | `b27a215626416e863833130ae41f2f85dcdc362c7dbbd7472acff2a26a62d1e0` |
| Frozen prior sibling | `models/h_m01_size_assessment_anchored_prior.stan` | `5d10daf82ecd9314ed3814a09becb63a1a4d6d8af28c7be5423ab6a73ba735d8` |
| Preregistration | `applications/seu_sensitivity_study/PREREGISTRATION.md` | `e5aa875928972bb24c51877c2482960c2b8cfb01fef98e42e9c95bf482f656d0` |

The fact output also records the SHA-256 of each prepared input it read.

A draft of this note was reviewed by an independent agent before it was given to the author. The review led to:

- recovery of arm-level sensitivity in the separability rule, and the dispersion ratio;
- a ceiling reassessment in place of inherited ceiling claims;
- menu-clustered standard errors;
- narrower wording for interval-width ratios;
- explicit held-out statistics, with M2 and M3 limited to grouped LOO;
- corrected statements of the α–δ symmetry, the slope and $R^2$;
- the hiring T1 and matched T2 scenarios.

No result was involved.

**Planned outputs.**

- Phase 2: `applications/seu_sensitivity_study/results/item_effects_simulation_<date>_v1/`.
- Phase 3: `applications/seu_sensitivity_study/results/item_effects_fits_<date>_v1/`.
- Runners: `local/item_effects_simulation_<date>.py` and `local/item_effects_fits_<date>.py`, each with
  `--prepare`, `--run` and `--report`.
- Stan models: `models/h_m01_item_effects.stan`, `models/h_m01_item_effects_menu.stan`,
  `models/h_m01_item_effects_size_by_arm.stan` and a simulator, `models/h_m01_item_effects_sim.stan`.

Each output directory records the authorization, the toolchain and the SHA-256 of this specification.

## Appendix: verified against files versus assumed

**Verified against files:**

- Every count in section 2.2.
- The quoted results values and generated tables.
- The frozen model's structure, priors and generated quantities.
- The frozen sampler settings (`local/venture_utility_20261102.py`) and gates
  (`confirmatory_analysis.assert_sampler_gates`, `confirmatory_reporting.fit_payload`).
- The A4 calculator's hard-coded softmax.
- That the saved M0 primary and presentation-only chains exist and contain `log_lik` and `y_pred`.
- The `HIR0128` tie and GPT-4o's position-3 choices in both presentations (prepared matched observations).
- The α–δ symmetry of section 4.2, by direct algebra on the frozen likelihood's form.
- The arm64 runtimes and tree depths.
- The recovery-campaign settings (500/500).
- Free disk space and hardware (10 cores, 16 GiB).

**Assumed:**

- The runtime multipliers for M1–M3.
- That ten datasets per scenario suffice for the stated purposes.
- The provisional prior scales for τ, the menu scales and $\sigma_{\mathrm{size}}$.
- The T1–T3 parameter patterns.
- That simulation chains reduced to `y_pred` take 0.1–0.3 GB.
- That the projection-based loaders extend to the new parameters within 16 GiB.
