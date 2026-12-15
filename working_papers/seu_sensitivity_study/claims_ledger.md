# Claims Ledger: SEU Sensitivity Study Article

Drafted 2026-12-01 against baseline commit `d87cd8a`; extended 2026-12-04 for exploratory item effects and
reconciled with the independent accuracy review (brief section 15). "Key" is the generated value quoted with
`{{< meta … >}}` (prefix `rv.` from `reports/applications/seu_sensitivity_study/data/results_values.yml`, `av.` from
`paper/data/article_values.yml`, `iv.` from `reports/applications/seu_sensitivity_study/data/item_effects_values.yml`).
Where no number is quoted, "Source" names the passage that supports the statement: R = `02_results.qmd`,
D = `01_study_design.qmd`, P = `PREREGISTRATION.md`, X = `EXPLORATORY_POSITION_STABLE_RESAMPLING_20261114.md`,
B = `article_outline.md`, IE = `03_item_effects.qmd`, S = `EXPLORATORY_ITEM_EFFECTS_20261202.md` (the item-effects
specification). "C#" refers to the claims in sections 4 and 11 of the brief. Sections: 1 Introduction,
2 Related work, 3 Measure, 4 Design, 5 Preregistered analysis, 6 Data, 7.1–7.5 Results, 8.1–8.4 Robustness,
9 Discussion (`tbl-claims`), 10 Limitations, A–G rendered appendices (IE-App = E, model/estimation = F,
amendment map = G), Abs = abstract.

## Design and conduct

| # | Statement | Key or source | Sections |
|:--|:--|:--|:--|
| D1 | 60 alternatives per domain (36 primary, 24 matched), three ordered consequences with these labels | `av.design.items_venture`, `av.design.consequences_venture`, `av.design.consequences_hiring`; D `#sec-procedure` | Abs, 1, 4 |
| D2 | Prespecified domain screen: threshold and retained scores; insurance excluded before production choices at 0.052 in the earlier screen, and also failed its quality-axis check | `av.screen.threshold`, `av.screen.r2_venture`, `av.screen.r2_hiring`; 0.052 is the preregistered constant (P, Scope); saved `results/pools/insurance/gate_report.json` (`checks.quality_axis`, `checks.predictive_validity`) | 4.2 |
| D2a | Each coordinate of the across-arm mean log ratio is targeted separately. The ridge prediction holds out the profile's response, conditioning on the precomputed profile embeddings, PCA and scaling; score averages coordinate-specific predictive R² values | D `#sec-screening`; `item_validation.py:244–280,623–709`; `configs/gate_thresholds.json`; prepared venture and hiring `gate_report.json` | 4.2 |
| D2b | Screen selects domains, not beliefs for the choice model; unlike the latent map it uses no choices. Neither accuracy nor decision quality follows from passing, nor nonidentification from failing | P Scope and Amendment 1; D `#sec-measurement`, `#sec-screening`; R, Domains and materials; §3.4 | 4.2 |
| D2c | Authored tiers guide sampling, quality-axis checks and filler diagnostics, not the likelihood. Both retained pools use the supervised fallback; gap balancing concerns the construction axis, not assessed utilities | D `#sec-menus`, `#sec-screening`, `#sec-ppc`; `item_validation.py` quality/gap checks and prepared gate records; `_display_evidence.qmd` | 4.1, 4.2 |
| D3 | Six configured arms, choice-request settings and reporting roles; no o3-mini temperature argument | `@tbl-arms`, D `#sec-procedure`, `_evidence.qmd#sec-evidence-settings`; `config.py:55–83,112–176`; archived staging | 4 |
| D4 | Nominal earlier assessment budget, separate reasoning headroom; choice-specific caps and answer-first format | `av.design.assessment_cap`, `av.design.choice_cap`, `@tbl-arms`; `study_runner.py:315–368`, `llm_extensions.py:124–140,200–214`, `prompts.py:56–86` | 4, B |
| D5 | Verbatim instructions | `av.instructions.startup.{neutral,seu,deliberative}`, `@tbl-instructions` | 4 |
| D6 | 140 menus per domain, 40 matched, 35 per size, two presentations | `av.design.menus_per_domain`, `av.design.paired_menus`, `av.design.menus_per_size` | 4, 8.2 |
| D7 | 24 merit keys; 40 paired menus per task | `av.design.matched_keys`, `av.design.paired_menus` | 4, 7.4 |
| D8 | 36 cells, 280 requests per cell, 10,080 requests, 2,880 matched | `av.design.cells`, `av.design.requests_per_cell`, `av.design.requests`, `av.design.matched_requests`, `rv.collection.records` | Abs, 1, 4, 6 |
| D9 | Preregistration frozen 2026-09-06; Amendments 1–9 and October 8 clarification precede *production choices*, not all pilot evidence or neutral assessments | P (banner, amendment headers); Amendment 2, September staged `_evidence.qmd` | 5, G |
| D10 | Decision rule, ROPEs, 26 named / 24 distinct decisions, no multiplicity adjustment | P Amendment 3, Amendment 5; R `#sec-decision-rule` | Abs, 1, 5, Table 2 |
| D11 | 24 planned fits (15 base + 9 prior), one aspect changed at a time | P Amendment 7; R `#sec-sensitivity` | 5 |
| D12 | Recovery: 40 datasets per campaign; 120 of 120 passed after replacements; amended realized-contrast coverage (distinct RQ1), and matched outside-ROPE detection conditional on simulated truths | `av.recovery.*`; `REALIZED_RECOVERY_VERIFICATION_20261007.md`, Realized Results | 5, F |
| D13 | Coupled seed clusters, not formal calibration or SBC; original simulated choices missing. Saved counts recompute, but the current exact JSON check fails on a later config hash, round-off and derived residual hashes | P October 8 clarification; `REALIZED_RECOVERY_VERIFICATION_20261007.md:66–85`; `analysis/verify_realized_recovery.py:547–565,647–661`; read-only recheck and commit `769e6e6` | 5, F |
| D14 | Collection on 2026-10-10; resolved/unresolved counts and rate; unresolved only at sizes 6 and 8; cells affected and worst cell | `rv.collection.resolved`, `.unresolved`, `.unresolved_pct`, `.unresolved_size6`, `.unresolved_size8`, `.cells_with_unresolved`, `.worst_cell_unresolved` | 6 |
| D15 | Types of unresolved responses; no fallback resolutions, whole-cell exclusions, repairs, imputation or recollection | R `#sec-conduct`; `results/post_collection_audit_20261010_v1/AUDIT.md:24–59`; `parsing.py:59–93` | 6, B |
| D16 | Provider token-limit stops; this stop reason was not itself an exclusion criterion | `rv.collection.openai_length_stops`, `rv.collection.anthropic_length_stops`; post-collection audit, Missingness | 6 |
| D17 | Sampler settings and gates; all 24 fits passed; max R-hat, min ESS, divergences | `rv.fits.warmup`, `.sampling`, `.draws`, `.adapt_delta`, `.max_rhat`, `.min_ess_bulk`, `.min_ess_tail`, `.divergences`, `rv.n.fits` | 6 |
| D18 | Replacement batch: no matches on reconciled listing (not proof of no remote creation), ceiling, reservations, completed batches, estimated cost | `rv.collection.ambiguous_matching`, `.ceiling`, `.ambiguous_reservation`, `.completed_batches`, `.cost`; `COLLECTION_RECOVERY_APPROVAL_20261010.md` | A |
| D18a | Requested endpoints vs provider-reported identifiers, consistent within each production choice arm | Archived stage request envelopes and bound batch `result_records`, checked by request hash and custom ID for every response; `@tbl-arms` covers the requested settings | A |
| D19 | Failed venture attempts | `rv.attempts.a1.*`, `rv.attempts.a2.*`, `@tbl-attempts` | 6, A |
| D20 | Two machines; fit counts; re-derivation and finite-point prior-model comparison, not bitwise replication | `rv.n.fits_x86`, `rv.n.fits_arm`, `rv.provenance.cross_venture`, `rv.provenance.cross_hiring`; saved `prior_equivalence_arm64_20261102_v1/result.json` | 6, A |
| D21 | Memory-bounded report; exact finite probe per fit, not full-chain equivalence check | `rv.n.a4_probe_draws`, `rv.n.a4_probes`; R `#sec-estimation` | A |
| D22 | Position-stable fits authorized 2026-11-04 after preregistered results. Scientific specification and balancing predates choice collection; operational settings reuse the subsequently accepted venture retry | P Amendment 4; R `#sec-conduct`, `@tbl-attempts`; `local/stable_subset_fits_20261104.py:44–55`; dated trace assessment | 8.2, A |
| D23 | Resampling was specified after preregistered results and before item effects; chains deleted 2026-11-16 with approval after checking projections | `av.resampling.approved_on`, `av.resampling.chains_retained`; X Authorization and Subsets; `position_stable_resampling_20261114_v1/chain_retention.json` | 8.2, A, D |
| D24 | Post hoc item work specified after preregistered and resampling results. Phased authorizations, NumPy simulator, exact maximizers, approved deletion of M0 simulation chains, conditional prior-H authorization, binding stop/resume, column-order fix and E1–E6. Prior-H manifests bind revised script; old Phase 2 reporter bytes not independently recovered | `iv.p2.m0_chains_deleted`; IE `#sec-ie-conduct`, `#sec-ie-errata`; S Authorization; Phase 2a, addendum, validation and Phase 3 records; prior-H fit manifests | 5, 10, A, IE-App |
| D25 | Item-effects fits: simulation planned and passed; real M2 fits all failed. Source inputs byte-identical, Stan inputs augmented. No new real M0. Prior-H criteria partly met; only two domain M1H fits authorized | `iv.p2.planned`, `iv.p2.passed`, `iv.p3.fits`, `iv.p3.passed`, `iv.p3.model.M2.fits`, `iv.p2.m1h.criteria_met`; Phase 3 and prior-H validation records; `local/item_effects_fits_20261203.py:84–98,140–156` | 8.4, IE-App |

## Results

| # | Statement | Key or source | Sections |
|:--|:--|:--|:--|
| R1 (C1) | Pooled maximizer shares among retained choices, equal row weighting, counting any exact maximizer: venture, hiring | `rv.venture.maximizer_venture`, `rv.hiring.maximizer_hiring`; P Amendment 8 | Abs, 1, 7.1, 8.3 |
| R2 (C1) | Below-maximum counts and regret by arm | `av.observed.venture.{claude_haiku_4_5,gpt_4o_mini,gpt_4o}.below`, `av.observed.venture.{gpt_4o,claude_haiku_4_5}.regret`, `@tbl-observed` | 7.1 |
| R3 | Pooled maximizer share by size 2 and 8 | `rv.venture.maximizer_venture_size2`, `_size8`, `rv.hiring.maximizer_hiring_size2`, `_size8` | 7.1 |
| R4 | Arm-specific size-two versus size-eight endpoint comparisons in venture, not monotonic changes or fitted slopes | `av.observed.venture.claude_haiku_4_5.maximizer_size2`, `_size8`, `av.observed.venture.claude_sonnet_4_5_thinking.maximizer_size2`, `_size8`; `@tbl-observed` | 7.1 |
| R5 | Matched maximizer shares | `rv.matched_rq5.maximizer_venture`, `rv.matched_rq5.maximizer_hiring` | 7.1, 8.3 |
| R6 | Family count: detections, distinct, by group | `rv.n.detected`, `.decisions`, `.detected_distinct`, `.distinct`, `.detected_venture`, `.detected_hiring`, `.detected_matched_rq5` | Abs, 1, 7.2, 7.4, 9 |
| R7 | Cell-level posterior medians at each fit's retained mean size; lower medians for the small configurations, not the inferential RQ1 contrasts | R `#sec-primary` (Cell Sensitivities); `@fig-cells` | 7.2 |
| R8 (C2) | Four flagship-minus-small ratios, all detected | `rv.{venture,hiring}.rq1_openai_flagship_minus_small.ratio`, `rv.{venture,hiring}.rq1_anthropic_flagship_minus_small.ratio` | Abs, 1, 7.2 |
| R9 | Illustration probabilities (GPT-4o, GPT-4o-mini, Haiku 4.5, venture, Δη = 0.05) | `rv.illus.venture_gpt_4o.p05`, `rv.illus.venture_gpt_4o_mini.p05`, `rv.illus.venture_claude_haiku_4_5.p05` | 3, 7.2 |
| R10 (C3) | GPT-4o-mini and Haiku 4.5 below GPT-4o in both domains | `rv.{venture,hiring}.rq1_gpt_4o_mini_minus_gpt_4o.ratio`, `rv.{venture,hiring}.rq1_claude_haiku_4_5_minus_gpt_4o.ratio` | 7.2 |
| R11 (C4) | Domain-dependent comparisons with GPT-4o (ratios and labels) | `rv.{venture,hiring}.rq1_{o3_mini,claude_sonnet_4_5,claude_sonnet_4_5_thinking}_minus_gpt_4o.{ratio,dec}` (`@tbl-rq1-domain`) | 1, 7.2 |
| R12 (C4) | RQ4: contrasts differing between domains, distinct, sign disagreements, orderings agreeing | `rv.rq4.rq1_differences_excluding_zero`, `rv.rq4.rq1_differences_excluding_zero_distinct`, `rv.rq4.rq1_sign_disagree`, `rv.rq4.orderings_agree` | 7.2, 9 |
| R13 | RQ4 orderings unchanged under each alternative prior; instruction-contrast domain differences include zero | R `#sec-rq4`; `rv.rq4.prior_{L,H,S}_orderings_agree`, `rv.rq4.rq2_*.difference` (not quoted) | 7.2 |
| R14 | Sonnet pair (Amendment 9) primary estimates; instability across variants | `rv.{venture,hiring}.sonnet.primary.est`, `.ratio`; R `#sec-sonnet` | 7.2 |
| R15 | Every RQ1 row has a contributing cell with a repetition flag | `rv.venture.repetition_qualified_rows`, `rv.hiring.repetition_qualified_rows` (not quoted); R `#sec-rq1` | 7.2, 9 |
| R16 (C5) | Four instruction ratios, none detected; hiring SEU interval excludes zero with median inside ROPE | `rv.{venture,hiring}.rq2_seu_maximizing_minus_neutral.ratio`, `rv.{venture,hiring}.rq2_deliberative_minus_neutral.ratio`, `rv.hiring.rq2_seu_maximizing_minus_neutral.est` | Abs, 1, 7.3 |
| R17 | Four upper interval endpoints near or below 1.25, lower endpoints above the reciprocal; chosen scale and model, not an equivalence decision | R `#sec-rq2`; R16 ratio keys and saved primary draws | 7.3, 9 |
| R18 | Hiring SEU sign resolution differs across separate presentation fits, not a difference estimate; every RQ2 contrast has a repetition-flagged cell | `rv.hiring.rq2_seu_maximizing_minus_neutral.presentation_2_only`; Appendix C tables | 7.3 |
| R19 | RQ3: DiDs, none excluding zero; widest venture DiD; sigma_cell; sigma_cell under prior H | `rv.venture.dids`, `rv.venture.widest_did.label`, `.est`, `rv.venture.sigma_cell`, `rv.hiring.sigma_cell`, `rv.venture.sigma_cell_prior_H`; `rv.{venture,hiring}.dids_excluding_zero` (not quoted) | 7.3 |
| R20 (C6) | Three task detections and three non-detections; matched size slope not a decision | `rv.matched_rq5.rq5_{gpt_4o,gpt_4o_mini,claude_haiku_4_5}_hiring_minus_procurement.ratio`, `rv.matched_rq5.rq6_gamma_size.ratio`, `rv.n.detected_matched_rq5` | Abs, 1, 7.4 |
| R21 (C6) | GPT-4o task contrast: presentation 1, repetition flags | `rv.matched_rq5.rq5_gpt_4o_hiring_minus_procurement.presentation_1_only`, `.rep` | 7.4 |
| R22 (C6) | GPT-4o-mini task contrast: repetition flags; scale-dependent | `rv.matched_rq5.rq5_gpt_4o_mini_hiring_minus_procurement.rep`; R `#sec-assessment-scale` | 7.4 |
| R23 (C6) | Haiku 4.5 task contrast: largest primary median, same label under full-menu, one-at-a-time checks, no repetition flag | `rv.matched_rq5.rq5_claude_haiku_4_5_hiring_minus_procurement.rep` (not quoted); R `#sec-rq5` | 7.4 |
| R24 | Ceiling cells: identity and count at fixed slope; all cells in the two primary domains decay eventually; prior H raises most ceiling upper quantiles, not a test of the lower range | `rv.matched_rq5.supremum_cells`, `@tbl-ceiling-cells`, `@tbl-ceiling`; P Amendment 7; `ceiling_diagnostics.py:158–225` | 7.4, 10, F |
| R25 | Assessment-SD rescaling with fixed equally weighted item references; three rows change descriptively; all SDs positive, RQ2 and slope invariant | R `#sec-assessment-scale`; P Amendment 6; `assessment_scale.py`; saved assembly references | 7.4, 9 |
| R26 (C7) | Size slopes in both domains, detected | `rv.venture.rq6_gamma_size.ratio`, `rv.hiring.rq6_gamma_size.ratio` | 7.5 |
| R27 | Size slope in venture presentation-only fits | `rv.venture.rq6_gamma_size.presentation_1_only`, `.presentation_2_only` | 7.5 |
| R28 (C7) | Size-trend flags; position-stable slopes | `rv.venture.flags_trend`, `rv.hiring.flags_trend`, `rv.{venture,hiring}.rq6_gamma_size.stable` | 7.5 |

## Robustness and model adequacy

| # | Statement | Key or source | Sections |
|:--|:--|:--|:--|
| K1 | Decisions and detections unchanged under all seven full-menu checks | `av.robustness.unchanged`, `av.robustness.detections_unchanged`; `@fig-robustness`, `@tbl-label-changes` | 8.1 |
| K2 | Presentation-only label changes and median sign changes | `@tbl-label-changes`; R `#sec-presentation` | 7.2, 8.1 |
| K3 | Utility midpoint: one primary label change | `rv.venture.rq1_claude_sonnet_4_5_thinking_minus_gpt_4o.utility_035`; R Utility Midpoint | 7.2, 8.1 |
| K4 | Prior shifts and width ratios; prior-H label changes | `rv.prior.max_shift_prior_{L,S,H}`, `rv.prior.max_width_prior_{L,S,H}`, `rv.venture.rq1_o3_mini_minus_gpt_4o.prior_H` | 8.1 |
| K5 (C8) | Position-stable subset: eligible, retained, retention, unanimous | `rv.collection.stable_everywhere_{venture,hiring}`, `rv.{venture,hiring}.stable_menus`, `.stable_retention`, `.stable_unanimous` | 8.2 |
| K6 (C8) | Estimands changed in the seed-42 subset and the named changes | `rv.{venture,hiring}.stable_changed`; `@tbl-stable-summary` | 1, 8.2, 9 |
| K7 (C8, exploratory) | Changed-estimand counts across draws and all-eligible fits | `av.resampling.venture.changed_draws_min`, `.changed_draws_max`, `av.resampling.hiring.changed_draws_min`, `@tbl-resampling-subsets` | 8.2, D |
| K8 (C2, exploratory) | Venture OpenAI contrast keeps its label in only some balancing draws; range of draw medians | `av.resampling.venture.rq1_openai_flagship_minus_small.draws_same_label`, `.draws_median_range` | 8.2, 9 (Table 6), D |
| K9 (exploratory) | Anthropic, hiring OpenAI, size slope and instruction labels across draws; eligible and draw menus; unanimous counts; fits passed; divergences | `av.resampling.{venture,hiring}.rq1_anthropic_flagship_minus_small.draws_same_label`, `av.resampling.hiring.rq1_openai_flagship_minus_small.draws_same_label`, `.draws_labels`, `av.resampling.{venture,hiring}.rq6_gamma_size.draws_same_label`, `av.resampling.{venture,hiring}.eligible_menus`, `.draw_menus`, `.all_unanimous`, `av.resampling.fits_passed`, `.divergences`, `.seed_first`, `.seed_last`, `.draws` | 8.2, D |
| K10 (post hoc) | Among examined draws, OpenAI labels and the hiring median slope sign align with inclusion of VEN0038 or HIR0099; not single-menu deletion effects | Saved resampling `plan.json`, `resampling_report.json` by-fit estimates, and collected item choices (not a generated numerical result) | D |
| K11 (C9) | Same-item repetition: observed fractions, predictive intervals, flagged cells | `rv.venture.repetition_venture`, `_band`, `rv.hiring.repetition_hiring`, `_band`, `rv.matched_rq5.repetition_venture`, `_band`, `rv.venture.repetition_cells_venture`, `rv.hiring.repetition_cells_hiring`, `rv.matched_rq5.repetition_cells_venture`; `@tbl-repetition-summary` | 8.3 |
| K12 | Maximizer shares under-predicted in venture and matched procurement and narrowly in hiring; fillers over-predicted in hiring and matched hiring. Does not localize deviations to specific menus | `rv.venture.maximizer_venture_band`, `rv.matched_rq5.maximizer_venture_band`; exact `results_evidence.json` `a4.pool` rows, confirmed by saved replicas | 8.3, 9 |
| K13 | Trend-flag shares are descriptive, not calibrated by nominal mass; matched hiring size-two share below interval | `rv.{venture,hiring,matched_rq5}.flags_trend_pct`, `rv.matched_rq5.maximizer_hiring_size2`, `_band`; P Amendment 8 | 8.3 |
| K14 | Displayed position flags; domain-level concentration in size-eight menus, not causal estimates | `rv.venture.flags_position`, `rv.hiring.flags_position`; R `#sec-positions`; P Amendment 8 | 8.3 |

## Exploratory item effects (brief section 11; add no decision)

Every row is exploratory and post hoc. Labels under M1, M3 and M1H are annotations. Interpretation follows the
separability limits (S section 8; IE `#sec-ie-separability`): non-separable arms are worded "not interpreted:
their sensitivity and item-effect scale did not separate in simulation at this design".

| # | Statement | Key or source | Sections |
|:--|:--|:--|:--|
| IE1 | Status: specified 2026-12-02 after all results, phases separately authorized, adds no decision, labels are annotations | IE status box; S Status | Abs, 1, 5, 8.4, IE-App, A |
| IE2 | M1 deviations shared across instructions, presentations and menus, separate arm/task blocks; τ prior, within-family centering and orthogonality; draw-wise alignment share describes fitted values. M2/M3 change one component of M1; M1H changes prior scales | IE `#sec-ie-estimand`, `#tbl-ie-models`; S sections 3–4; M1–M3 Stan models | 8.4 |
| IE3 | Medians of item-adjusted sensitivities above the primary medians for the reported blocks; different estimands, not a correction | `iv.p3.adjusted_above_primary`; IE `#sec-ie-arms` | 8.4 |
| IE4 (C15) | Simulation: no block met invention criterion. M0 flags repetition with small, approximately calibrated item effects, M1 does not; dispersion maxima compare between-dataset SDs of medians and median posterior SDs, not real-data undercoverage | `iv.p2.t0.inventing`, `iv.p2.t0.blocks`, `iv.p2.same_item.M0`, `.M1`, `iv.p2.t1.m0_dispersion_pools_max`, `iv.p2.t1.m0_dispersion_matched_max`; S §5.4; Phase 2a-calibration | 8.4 |
| IE5 | Separability is design- and truth-specific, conditional on valid simulation fits; o3-mini not classified; M1 domain instruction contrasts and size slopes interpreted | `iv.p2.t1.{hiring,venture,matched}.separable`, `.separable_arms`; S §§5.4,8; IE `#sec-ie-separability` | 8.4 |
| IE6 | Frozen priors attenuate GPT-4o in simulation; M1H reduces it; validation not clean (criteria met), so M1H fitted to the domains only | `iv.p2.m1h.criteria_met`; IE `#sec-ie-attenuation` | 8.4, IE-App |
| IE7 (C11) | Joint held-out log score on reversed presentations of the **same menus**, both directions summed, favoring M1 in every group under the declared descriptive rule. Joint over available instruction rows; SE clusters by task-menu | `iv.p3.held.{venture,hiring,matched}.diff`, `.se`; `@tbl-ie-heldout`; S §6; `local/item_effects_phase3_report_20261203.py:372–476` | Abs, 1, 8.4, 9, IE-App |
| IE8 (C11) | Same-item excess reduced, not accounted for: in-sample inside M1's interval; held out inside in one direction per group | `@tbl-ie-discrepancies` (in-sample and held-out verdicts; no value quoted in the prose) | Abs, 1, 8.4, 9, 10 |
| IE9 (C11) | Agreement over complete instruction triples above both models' predictions, pooled over tasks in matched; no mechanism identified | `iv.p3.cia.venture.M1`; `@tbl-ie-discrepancies`; `local/item_effects_phase3_report_20261203.py:238–257` | 8.4, 9, 10, IE-App |
| IE10 (C11) | In-sample reuse; same-menu reversal cannot distinguish stable deviations from symmetric positions; variation across menus can separate arm-wide terms in principle, not tested here. Grouped LOO unreliable by Pareto k. Probability-based A4 score rows not recomputed on working values | S §§5.1,6,8,12; IE `#sec-ie-limits`; `local/item_effects_phase3_report_20261203.py:267–302`; grouped LOO table | 8.4, 9, 10, IE-App |
| IE11 (C12) | 4 of 26 slots change label under M1: venture Sonnet 4.5 − GPT-4o (M0 and M1 estimates; also not detected under M3; not interpreted), both size slopes, matched o3-mini (M1 estimate; not interpreted) | `iv.p3.n_slots`, `iv.p3.changed.M1`, `iv.p3.slots.venture.rq1_claude_sonnet_4_5_minus_gpt_4o.{M0,M1}.est`, `iv.p3.slots.matched.rq5_o3_mini_hiring_minus_procurement.M1.est`; `@fig-ie-slots`, `@tbl-ie-slots-*` | 7.2, 7.4, 8.4, 9 (Table 6) |
| IE12 (C12) | Venture Sonnet 4.5 thinking − GPT-4o not detected under M3 only; M1H agrees with M1 in all pool slots; every other slot keeps its label | `iv.p3.m1h_agrees_pools`; IE `#sec-ie-slots` | 8.4, 9 (Table 6) |
| IE13 (C12) | Interpreted slots per group; hiring Anthropic flagship − small the only interpreted within-vendor contrast (M1 and M0 ratios); unchanged labels are not robustness evidence where not interpreted | `iv.p3.interpreted.{venture,hiring,matched}`, `iv.p3.slots.hiring.rq1_anthropic_flagship_minus_small.{M1,M0}.ratio`; slot `status` keys | 8.4, 9 (Table 6) |
| IE14 (C12) | M1 interval widths relative to M0; not evidence of undercoverage | `iv.p3.width.M1`; S section 8 | 8.4 |
| IE15 (C13) | M1 size-slope medians inside ROPE despite sign resolution. M3 arm means meet rule, individual medians have both signs; model validated in venture only, LOO comparison unreliable. T2 venture dispersion and coverage of valid simulated fits; no valid real-data M2 fit | `iv.p3.slots.{venture,hiring}.size_slope.M1.est`, `iv.p3.m3.{venture,hiring}.arm_mean`, `iv.p3.m3.venture.negative`, `.positive`, `iv.p2.m2.slope_M1.dispersion`, `iv.p2.m2.slope_M2.covered`, `iv.p3.model.M2.fits`; S §5.2 | 1, 7.5, 8.4, 9, 10 |
| IE16 (C14) | Alignment: in hiring, the only interpreted difference from GPT-4o excluding zero is Haiku 4.5's; Sonnet intervals include zero; Haiku shares in both domains; no interpreted venture difference | `iv.p3.r2diff.hiring.claude_haiku_4_5_minus_gpt_4o.est`, `iv.p3.arm.{venture,hiring}.claude_haiku_4_5.r2`; `@tbl-ie-r2diff`, `@tbl-ie-arms-*` | 8.4 |
| IE17 (C14) | GPT-4o-mini shares similarly low, not interpreted | `@tbl-ie-arms-venture`, `@tbl-ie-arms-hiring` (`iv.p3.arm.{venture,hiring}.gpt_4o_mini.r2`, not quoted) | 8.4 |
| IE18 | Ceilings classified at 20 selected working-value draws, not all posterior draws. Exact-maximizer status and an unequal menu, not evaluated slices; upper-quantile comparison to M0 primary only. γ0 excursion not prior dominance | `iv.p3.ceiling.assessed`, `iv.p3.gamma0.m0_excursion`; IE `tbl-ie-ceiling`, `tbl-ie-prior`; S §12 and `local/item_effects_phase3_report_20261203.py:620–640` | IE-App |
| IE19 | Both matched tasks reuse the corresponding domain observations; not independent corroboration | S §§2.2,12; frozen prepared inputs and retained observation mappings for both domains and matched | 7.4, 9, IE-App |

## Construct and interpretation (no number)

| # | Statement | Source | Sections |
|:--|:--|:--|:--|
| I1 (C10) | Benchmark uses each arm's parsed and normalized stated probabilities and analyst-fixed utilities; fitted sensitivity is per assessed gap, not raw maximizer frequency, calibration or outcome quality | R `#sec-what-measured`; D `#sec-motivation`; `data_preparation.py:189–221` and anchored Stan likelihood | Abs, 1, 3, 9, 10 |
| I2 (C10) | Anchoring removes latent-map/scale trade-off in original design. Scalar identification conditional on fixed values does not imply precision or likelihood identification of the hierarchical decomposition | P Amendment 1; cited methodology v1 §3.3/Appendix B.1; D `#sec-measurement`; `local/seu_sensitivity_frontier_model_review.md:15–37,278–319`; anchored Stan | 1, 3 |
| I3 | SEU instruction does not supply the analyst's utilities | R `#sec-what-measured`; `av.instructions.*` | 4, 7.3, 9, 10 |
| I4 | SEU-instruction effect could reflect explicit calculation on displayed probabilities | P 2026-10-08 clarification (RQ2 interpretation) | 7.3 |
| I5 | Arms are configured treatments; no contrast isolates scale or reasoning | P Model-arm interpretation; D RQ1 | 4, 7.2, 9, 10 |
| I6 | Task difference identifies no fairness concern or mechanism | R `#sec-rq5`; D RQ5 | 7.4, 9 |
| I7 | Size slope provisional; four qualifications | R `#sec-rq6` | 7.5, 9 |
| I8 | Model-extension discussion: item effects and arm-specific slopes fitted exploratorily (§8.4); menu-level sensitivity not estimable; discrete mixture and position terms remain proposals; no mechanism established | R For Behavioral Scientists; IE Summary 2, 6, 8, `#sec-ie-limits` | 9 |
| I9 | Three measurement lessons | R For Data Scientists | 9 |
| I10 | Domain and task results are not independent: the matched fit reuses the matched-family choices in each domain's fit | S section 2.2 and section 12; IE `#sec-ie-limits` | 9 |

## Introduction revisions of 2026-12-12 (brief section 12)

| # | Statement | Source | Sections |
|:--|:--|:--|:--|
| M1 | DeLLMa evaluated on agricultural planning and stock selection, not on all motivating application domains | `liu2024` arXiv:2402.02392v3 §§4.1–4.2 | 1 |
| M2 | Language models' choices between job candidates examined experimentally | `rozado2025` abstract (arXiv:2505.17049), read 2026-12-12 | 1 |
| M3 | Agents built on language models studied shopping on a user's behalf in a simulated web store | `cherep2025` abstract (arXiv:2509.25609), read 2026-12-12 | 1 |
| M4 | Ramsey: laws of probability as laws of consistency for partial belief, analogous to formal logic for full belief | `ramsey1931`, pp. 156–198 (author's comment; archive text checked) | 1 |
| M5 | Consistency is SEU consistency under analyst-fixed utilities and an "as if" relation; no causal claim | Author's comment of 2026-12-12; R `#sec-what-measured` (construct) | Abs, 1 |
| M6 | Conditional-logit slope on assessed utility; inverse SD of independent Gumbel shocks for fixed units; distinct from decoding temperature, absent from o3-mini requests | §3.2 (`eq-softmax`); `@tbl-arms`; archived settings | 1, 3.2 |
| M7 | SEU leaves picking among tied maxima free. Under softmax identity within any tied set is uninformative conditional on choosing it; the set's probability can still inform α. All assessed maxima count as maximizing | `eq-softmax`; D `#sec-ppc`; methodology v1 Appendix A; `ullmannmargalit1977` | 1, 3.2, 8.2 |
| M8 | The position-stable rule treats a cell that picks differently between tied maxima across orders as unstable; every arm's assessments tie the two best alternatives on some menus in each domain | D `#sec-display-ties` (`_display_evidence.qmd`: nonzero top-two ties for all six arms in venture/all and hiring/all); D `#sec-screening` (rule) | 1, 8.2 |

## Revisions of 2026-12-13 (brief section 13)

| # | Statement | Source | Sections |
|:--|:--|:--|:--|
| M9 | The size slope's sign was left open; a cognitive-load reading is a hypothesis | P line 160 (two-sided ROPE for `gamma_size`); D RQ6 ("A cognitive-load interpretation is a hypothesis … Its sign is left open") | 1, 7.5 |
| M10 | At constant sensitivity, adding strictly submaximal alternatives to an unchanged menu reduces total maximizer mass. Observed size groups differ in items and gaps; primary slope uses the choice likelihood, not pooled shares | D RQ6; `eq-softmax`; `rv.{venture,hiring}.maximizer_*_size2`, `_size8` (quoted in 7.1) | 3.2, 7.1, 7.5 |
| M11 | Two authored contenders, then weak fillers; disregarding fillers could affect the fitted slope but is not identified by filler over-prediction | D `#sec-menus` (variant D recipe); primary likelihood; K12 | 7.5 |
| M12 | Bini et al. use rational-investor role prompts that also name expected utility. Role framing and task-specific classifications differ from this study | `bini2026` arXiv:2602.09362v1, prompt analysis and Tables 7–9 | 2, 9 |
| M13 | Arm-averaged instruction posterior for the chosen unit, not an equivalence or an arm-specific bound | R16/R17; R `#sec-rq2` | 9 |
| M14 | Answer-first instructions constrain visible output, not unobserved reasoning. Maximizer shares were high under the neutral instruction | D response format; `@tbl-arms`; retained exact-maximizer rows from the bound primary input files | 9 |
| M15 | Sonnet thinking − Sonnet: interval above zero in hiring, includes zero in venture (descriptive) | R14 (`rv.{venture,hiring}.sonnet.primary.est`) | 9 |

## Cited comparisons (one sentence each, §9 of the brief)

| Key | Statement | Basis | Section |
|:--|:--|:--|:--|
| `andrews2026` | Label-free graded penalties relative to rationalizability, including an SEU instantiation; distinct from anchored sensitivity to known assessed gaps | arXiv:2608.05015v1 abstract and §4 | 2 |
| `pal2025` | Calibration in static tasks is not sufficient for confidence/action consistency in their interactive tasks | arXiv:2511.13240v3, abstract | 2, 9 |
| `tak2026` | Higher axiom compliance for thinking-enabled configurations and near-EV behavior in the examined tasks, not the intervention tested here | arXiv:2601.22329v1 §§3–4 | 2, 9 |
| `bini2026` | Rational-investor prompting and explicit instructions on bias tasks, not this study's estimand | arXiv:2602.09362v1 Tables 7–9 | 2, 9 |
