# Claims Ledger: SEU Sensitivity Study Article

Drafted 2026-12-01 against baseline commit `d87cd8a`; extended 2026-12-04 for the exploratory item effects (brief
section 11). One row per empirical statement in the article. "Key" is the generated value quoted with
`{{< meta … >}}` (prefix `rv.` from `reports/applications/seu_sensitivity_study/data/results_values.yml`, `av.` from
`paper/data/article_values.yml`, `iv.` from `reports/applications/seu_sensitivity_study/data/item_effects_values.yml`).
Where no number is quoted, "Source" names the passage that supports the statement: R = `02_results.qmd`,
D = `01_study_design.qmd`, P = `PREREGISTRATION.md`, X = `EXPLORATORY_POSITION_STABLE_RESAMPLING_20261114.md`,
B = `article_outline.md`, IE = `03_item_effects.qmd`, S = `EXPLORATORY_ITEM_EFFECTS_20261202.md` (the item-effects
specification). "C#" refers to the claims in sections 4 and 11 of the brief. Sections: 1 Introduction,
2 Related work, 3 Measure, 4 Design, 5 Preregistered analysis, 6 Data, 7.1–7.5 Results, 8.1–8.4 Robustness,
9 Discussion (Table 6 = `tbl-claims`), 10 Limitations, A–F appendices, IE-App = the exploratory item-effects
appendix (after D), Abs = abstract.

## Design and conduct

| # | Statement | Key or source | Sections |
|:--|:--|:--|:--|
| D1 | 60 alternatives per domain (36 primary, 24 matched), three ordered consequences with these labels | `av.design.items_venture`, `av.design.consequences_venture`, `av.design.consequences_hiring`; D `#sec-procedure` | Abs, 1, 4 |
| D2 | Prespecified domain screen: threshold and retained scores; insurance excluded before choices at 0.052 | `av.screen.threshold`, `av.screen.r2_venture`, `av.screen.r2_hiring`; 0.052 is the preregistered constant (P, Scope); R, Domains and materials | 4.2 |
| D2a | Profile embeddings predict stated assessments: ridge regression on each across-arm mean log ratio, leaving out whole profiles; domain score averages the coordinate-specific R² values | D `#sec-screening`; `applications/seu_sensitivity_study/item_validation.py` (`_check_predictive_validity`, `_r2_for`, `_ridge_loo_r2`, lines 280–285) | 4.2 |
| D2b | Screen selects domains, not beliefs for the choice model; unlike the latent map it uses no choices. Neither accuracy nor decision quality follows from passing, nor nonidentification from failing | P Scope and Amendment 1; D `#sec-measurement`, `#sec-screening`; R, Domains and materials; §3.4 | 4.2 |
| D3 | Six arms and their request settings | `@tbl-arms` (`_generated/arms.qmd`); D `#sec-procedure` | 4 |
| D4 | Assessment output cap; choice output cap | `av.design.assessment_cap`, `av.design.choice_cap` | 4 |
| D5 | Verbatim instructions | `av.instructions.startup.{neutral,seu,deliberative}`, `@tbl-instructions` | 4 |
| D6 | 140 menus per domain, 40 matched, 35 per size, two presentations | `av.design.menus_per_domain`, `av.design.paired_menus`, `av.design.menus_per_size` | 4, 8.2 |
| D7 | 24 merit keys; 40 paired menus per task | `av.design.matched_keys`, `av.design.paired_menus` | 4, 7.4 |
| D8 | 36 cells, 280 requests per cell, 10,080 requests, 2,880 matched | `av.design.cells`, `av.design.requests_per_cell`, `av.design.requests`, `av.design.matched_requests`, `rv.collection.records` | Abs, 1, 4, 6 |
| D9 | Preregistration frozen 2026-09-06; Amendments 1–9 and the 2026-10-08 clarification before collection, with dates | P (banner, amendment headers) | 5, F |
| D10 | Decision rule, ROPEs, 26 named / 24 distinct decisions, no multiplicity adjustment | P Amendment 3, Amendment 5; R `#sec-decision-rule` | Abs, 1, 5, Table 2 |
| D11 | 24 planned fits (15 base + 9 prior), one aspect changed at a time | P Amendment 7; R `#sec-sensitivity` | 5 |
| D12 | Recovery: 40 datasets per campaign; 120 of 120 passed; coverage counts; matched outside-ROPE detection | `av.recovery.*` | 5, E |
| D13 | Recovery limits: 40 coupled seed clusters, not formal calibration, no SBC for the anchored model | P 2026-10-08 banner; D `#sec-preparation` | 5, E |
| D14 | Collection on 2026-10-10; resolved/unresolved counts and rate; unresolved only at sizes 6 and 8; cells affected and worst cell | `rv.collection.resolved`, `.unresolved`, `.unresolved_pct`, `.unresolved_size6`, `.unresolved_size8`, `.cells_with_unresolved`, `.worst_cell_unresolved` | 6 |
| D15 | Types of unresolved responses; none repaired, imputed or recollected | R `#sec-conduct` | 6 |
| D16 | Responses ending at output cap | `rv.collection.openai_length_stops`, `rv.collection.anthropic_length_stops` | 6 |
| D17 | Sampler settings and gates; all 24 fits passed; max R-hat, min ESS, divergences | `rv.fits.warmup`, `.sampling`, `.draws`, `.adapt_delta`, `.max_rhat`, `.min_ess_bulk`, `.min_ess_tail`, `.divergences`, `rv.n.fits` | 6 |
| D18 | Replacement batch: matching batches, ceiling, reservations, completed batches, estimated cost | `rv.collection.ambiguous_matching`, `.ceiling`, `.ambiguous_reservation`, `.completed_batches`, `.cost` | A |
| D19 | Failed venture attempts | `rv.attempts.a1.*`, `rv.attempts.a2.*`, `@tbl-attempts` | 6, A |
| D20 | Two machines; fit counts; re-derivation differences | `rv.n.fits_x86`, `rv.n.fits_arm`, `rv.provenance.cross_venture`, `rv.provenance.cross_hiring` | 6, A |
| D21 | Memory-bounded report; probe draws and fits matched | `rv.n.a4_probe_draws`, `rv.n.a4_probes` | A |
| D22 | Position-stable fits authorized 2026-11-04 after other results, specification frozen before collection | R `#sec-conduct` (Deviations) | 8.2, A |
| D23 | Exploratory resampling: authorized date; chains deleted 2026-11-16 with author approval after projections confirmed | `av.resampling.approved_on`, `av.resampling.chains_retained`; B section 10 | 8.2, A, D |
| D24 | Exploratory item effects: not preregistered, motivated by the predictive checks, specified 2026-12-02 after all results, phased authorizations; three departures (NumPy simulator, exact maximizer rule, M0 simulation chains deleted with approval); prior-H addendum after simulation results, validation not clean, two domain fits authorized as annotation; binding stop and resume; column-major read error, fix checked against simulation truth, Phase 2 ceiling claim withdrawn (E1); runner-script hashes no longer match the dated notes (E5); errata in the report | `iv.p2.m0_chains_deleted`; IE `#sec-ie-conduct`, `#sec-ie-errata`; S Authorization; Phase 2a, addendum, validation and Phase 3 records | 5, 10, A, IE-App |
| D25 | Item-effects fits: simulation planned and passed; real-data fits, passed, M2 fits none passed; inputs byte-identical to the corresponding frozen fits; M0 not refitted; M1H validation criteria met, then only the two domain fits authorized, matched not run | `iv.p2.planned`, `iv.p2.passed`, `iv.p3.fits`, `iv.p3.passed`, `iv.p3.model.M2.fits`, `iv.p2.m1h.criteria_met`; IE `#sec-ie-conduct`; Phase 3 record, Authorizations | 8.4, IE-App |

## Results

| # | Statement | Key or source | Sections |
|:--|:--|:--|:--|
| R1 (C1) | Pooled maximizer shares: venture, hiring | `rv.venture.maximizer_venture`, `rv.hiring.maximizer_hiring` | Abs, 1, 7.1, 8.3 |
| R2 (C1) | Below-maximum counts and regret by arm | `av.observed.venture.{claude_haiku_4_5,gpt_4o_mini,gpt_4o}.below`, `av.observed.venture.{gpt_4o,claude_haiku_4_5}.regret`, `@tbl-observed` | 7.1 |
| R3 | Pooled maximizer share by size 2 and 8 | `rv.venture.maximizer_venture_size2`, `_size8`, `rv.hiring.maximizer_hiring_size2`, `_size8` | 7.1 |
| R4 | Arm-specific size patterns in venture | `av.observed.venture.claude_haiku_4_5.maximizer_size2`, `_size8`, `av.observed.venture.claude_sonnet_4_5_thinking.maximizer_size2`, `_size8`; `@tbl-observed` | 7.1 |
| R5 | Matched maximizer shares | `rv.matched_rq5.maximizer_venture`, `rv.matched_rq5.maximizer_hiring` | 7.1, 8.3 |
| R6 | Family count: detections, distinct, by group | `rv.n.detected`, `.decisions`, `.detected_distinct`, `.distinct`, `.detected_venture`, `.detected_hiring`, `.detected_matched_rq5` | Abs, 1, 7.2, 7.4, 9 |
| R7 | Cell-level regularities in Figure 2 | R `#sec-primary` (Cell Sensitivities) | 7.2 |
| R8 (C2) | Four flagship-minus-small ratios, all detected | `rv.{venture,hiring}.rq1_openai_flagship_minus_small.ratio`, `rv.{venture,hiring}.rq1_anthropic_flagship_minus_small.ratio` | Abs, 1, 7.2 |
| R9 | Illustration probabilities (GPT-4o, GPT-4o-mini, Haiku 4.5, venture, Δη = 0.05) | `rv.illus.venture_gpt_4o.p05`, `rv.illus.venture_gpt_4o_mini.p05`, `rv.illus.venture_claude_haiku_4_5.p05` | 3, 7.2 |
| R10 (C3) | GPT-4o-mini and Haiku 4.5 below GPT-4o in both domains | `rv.{venture,hiring}.rq1_gpt_4o_mini_minus_gpt_4o.ratio`, `rv.{venture,hiring}.rq1_claude_haiku_4_5_minus_gpt_4o.ratio` | 7.2 |
| R11 (C4) | Domain-dependent comparisons with GPT-4o (ratios and labels) | `rv.{venture,hiring}.rq1_{o3_mini,claude_sonnet_4_5,claude_sonnet_4_5_thinking}_minus_gpt_4o.{ratio,dec}` (`@tbl-rq1-domain`) | 1, 7.2 |
| R12 (C4) | RQ4: contrasts differing between domains, distinct, sign disagreements, orderings agreeing | `rv.rq4.rq1_differences_excluding_zero`, `rv.rq4.rq1_differences_excluding_zero_distinct`, `rv.rq4.rq1_sign_disagree`, `rv.rq4.orderings_agree` | 7.2, 9 |
| R13 | RQ4 orderings unchanged under each alternative prior; instruction-contrast domain differences include zero | R `#sec-rq4`; `rv.rq4.prior_{L,H,S}_orderings_agree`, `rv.rq4.rq2_*.difference` (not quoted) | 7.2 |
| R14 | Sonnet pair (Amendment 9) primary estimates; instability across variants | `rv.{venture,hiring}.sonnet.primary.est`, `.ratio`; R `#sec-sonnet` | 7.2 |
| R15 | Every RQ1 row has a contributing cell with a repetition flag | `rv.venture.repetition_qualified_rows`, `rv.hiring.repetition_qualified_rows` (not quoted); R `#sec-rq1` | 7.2, 9 |
| R16 (C5) | Four instruction ratios, none detected; hiring SEU interval excludes zero with median inside ROPE | `rv.{venture,hiring}.rq2_seu_maximizing_minus_neutral.ratio`, `rv.{venture,hiring}.rq2_deliberative_minus_neutral.ratio`, `rv.hiring.rq2_seu_maximizing_minus_neutral.est` | Abs, 1, 7.3 |
| R17 | Upper ends of the four instruction intervals near or below 1.25 (description of the posterior) | R `#sec-rq2` | 7.3 |
| R18 | Hiring SEU contrast by presentation; venture SEU contrast repetition-flagged cells | `rv.hiring.rq2_seu_maximizing_minus_neutral.presentation_2_only`, `rv.venture.rq2_seu_maximizing_minus_neutral.rep` | 7.3 |
| R19 | RQ3: DiDs, none excluding zero; widest venture DiD; sigma_cell; sigma_cell under prior H | `rv.venture.dids`, `rv.venture.widest_did.label`, `.est`, `rv.venture.sigma_cell`, `rv.hiring.sigma_cell`, `rv.venture.sigma_cell_prior_H`; `rv.{venture,hiring}.dids_excluding_zero` (not quoted) | 7.3 |
| R20 (C6) | Three task detections and three non-detections; matched size slope not a decision | `rv.matched_rq5.rq5_{gpt_4o,gpt_4o_mini,claude_haiku_4_5}_hiring_minus_procurement.ratio`, `rv.matched_rq5.rq6_gamma_size.ratio`, `rv.n.detected_matched_rq5` | Abs, 1, 7.4 |
| R21 (C6) | GPT-4o task contrast: presentation 1, repetition flags | `rv.matched_rq5.rq5_gpt_4o_hiring_minus_procurement.presentation_1_only`, `.rep` | 7.4 |
| R22 (C6) | GPT-4o-mini task contrast: repetition flags; scale-dependent | `rv.matched_rq5.rq5_gpt_4o_mini_hiring_minus_procurement.rep`; R `#sec-assessment-scale` | 7.4 |
| R23 (C6) | Haiku 4.5 task contrast: unchanged under every check, no repetition flag | `rv.matched_rq5.rq5_claude_haiku_4_5_hiring_minus_procurement.rep` (not quoted); R `#sec-rq5` | 7.4 |
| R24 | Ceiling cells: number and identity; all primary cells decay; prior H raises most upper quantiles | `rv.matched_rq5.supremum_cells`, `@tbl-ceiling-cells`, `@tbl-ceiling` | 7.4, 10, E |
| R25 | Assessment scale: three rows change descriptively; invariances | R `#sec-assessment-scale`; `rv.a6.*` (not quoted) | 7.4 |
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
| K10 (post hoc) | Draws split by containing VEN0038 (venture) and HIR0099 (hiring) | B section 10 (not in generated values; stated without numbers) | D |
| K11 (C9) | Same-item repetition: observed fractions, predictive intervals, flagged cells | `rv.venture.repetition_venture`, `_band`, `rv.hiring.repetition_hiring`, `_band`, `rv.matched_rq5.repetition_venture`, `_band`, `rv.venture.repetition_cells_venture`, `rv.hiring.repetition_cells_hiring`, `rv.matched_rq5.repetition_cells_venture`; `@tbl-repetition-summary` | 8.3 |
| K12 | Maximizer shares under-predicted (venture, matched procurement); fillers over-predicted (hiring, matched hiring) | `rv.venture.maximizer_venture_band`, `rv.matched_rq5.maximizer_venture_band`; R Choice Patterns | 8.3, 9 |
| K13 | Trend-flag shares; matched hiring size-two share outside interval | `rv.{venture,hiring,matched_rq5}.flags_trend_pct`, `rv.matched_rq5.maximizer_hiring_size2`, `_band` | 8.3 |
| K14 | Position flags, concentrated in menus of eight | `rv.venture.flags_position`, `rv.hiring.flags_position`; R `#sec-positions` | 8.3 |

## Exploratory item effects (brief section 11; add no decision)

Every row is exploratory and post hoc. Labels under M1, M3 and M1H are annotations. Interpretation follows the
separability limits (S section 8; IE `#sec-ie-separability`): non-separable arms are worded "not interpreted:
their sensitivity and item-effect scale did not separate in simulation at this design".

| # | Statement | Key or source | Sections |
|:--|:--|:--|:--|
| IE1 | Status: specified 2026-12-02 after all results, phases separately authorized, adds no decision, labels are annotations | IE status box; S Status | Abs, 1, 5, 8.4, IE-App, A |
| IE2 | M1 working value and deviation shared across instructions, presentations and menus; τ prior; orthogonality constraint; item-adjusted sensitivity a different estimand; alignment share; M2, M3, M1H each change one thing | IE `#sec-ie-estimand`, `#tbl-ie-models`; S sections 3–4 | 8.4 |
| IE3 | Item-adjusted sensitivity above primary for all arms and blocks; expected, not a correction | `iv.p3.adjusted_above_primary`; IE `#sec-ie-arms` | 8.4 |
| IE4 (C15) | Simulation: no invented item effects; M0 flags repetition under small item effects, M1 does not; M0 intervals too narrow for own estimates (maxima) | `iv.p2.t0.inventing`, `iv.p2.t0.blocks`, `iv.p2.same_item.M0`, `.M1`, `iv.p2.t1.m0_dispersion_pools_max`, `iv.p2.t1.m0_dispersion_matched_max` | 8.4 |
| IE5 | Separability classes by design and arms; o3-mini not classified; instruction contrasts and size slopes interpreted | `iv.p2.t1.{hiring,venture,matched}.separable`, `.separable_arms`; IE `#sec-ie-separability` | 8.4 |
| IE6 | Frozen priors attenuate GPT-4o in simulation; M1H reduces it; validation not clean (criteria met), so M1H fitted to the domains only | `iv.p2.m1h.criteria_met`; IE `#sec-ie-attenuation` | 8.4, IE-App |
| IE7 (C11) | Held-out log density better under M1 in every group, by the pre-declared rule | `iv.p3.held.{venture,hiring,matched}.diff`, `.se`; `@tbl-ie-heldout` | Abs, 1, 8.4, 9 (Table 6) |
| IE8 (C11) | Same-item excess reduced, not accounted for: in-sample inside M1's interval; held out inside in one direction per group | `@tbl-ie-discrepancies` (in-sample and held-out verdicts; no value quoted in the prose) | Abs, 1, 8.4, 9, 10 |
| IE9 (C11) | Cross-instruction agreement far above both models' predictions; dependence remains | `iv.p3.cia.venture.M1` | 8.4, 9, 10 |
| IE10 (C11) | In-sample optimism; item vs symmetric position preferences not separable; grouped LOO unreliable by Pareto k | IE `#sec-ie-limits`, Grouped LOO; S section 12 | 8.4, 9, 10 |
| IE11 (C12) | 4 of 26 slots change label under M1: venture Sonnet 4.5 − GPT-4o (M0 and M1 estimates; also not detected under M3; not interpreted), both size slopes, matched o3-mini (M1 estimate; not interpreted) | `iv.p3.n_slots`, `iv.p3.changed.M1`, `iv.p3.slots.venture.rq1_claude_sonnet_4_5_minus_gpt_4o.{M0,M1}.est`, `iv.p3.slots.matched.rq5_o3_mini_hiring_minus_procurement.M1.est`; `@fig-ie-slots`, `@tbl-ie-slots-*` | 7.2, 7.4, 8.4, 9 (Table 6) |
| IE12 (C12) | Venture Sonnet 4.5 thinking − GPT-4o not detected under M3 only; M1H agrees with M1 in all pool slots; every other slot keeps its label | `iv.p3.m1h_agrees_pools`; IE `#sec-ie-slots` | 8.4, 9 (Table 6) |
| IE13 (C12) | Interpreted slots per group; hiring Anthropic flagship − small the only interpreted within-vendor contrast (M1 and M0 ratios); unchanged labels are not robustness evidence where not interpreted | `iv.p3.interpreted.{venture,hiring,matched}`, `iv.p3.slots.hiring.rq1_anthropic_flagship_minus_small.{M1,M0}.ratio`; slot `status` keys | 8.4, 9 (Table 6) |
| IE14 (C12) | M1 interval widths relative to M0; not evidence of undercoverage | `iv.p3.width.M1`; S section 8 | 8.4 |
| IE15 (C13) | Size slope under M1: medians inside ROPE, intervals exclude zero; M3 arm average detected; venture arm slopes of both signs; M3 − M1 LOO unreliable; T2 coverage of M1 and M2; M2 real fits all failed | `iv.p3.slots.{venture,hiring}.size_slope.M1.est`, `iv.p3.m3.{venture,hiring}.arm_mean`, `iv.p3.m3.venture.negative`, `.positive`, `iv.p2.m2.slope_M1.dispersion`, `iv.p3.model.M2.fits` | 1, 7.5, 8.4, 9, 10 |
| IE16 (C14) | Alignment: in hiring, the only interpreted difference from GPT-4o excluding zero is Haiku 4.5's; Sonnet intervals include zero; Haiku shares in both domains; no interpreted venture difference | `iv.p3.r2diff.hiring.claude_haiku_4_5_minus_gpt_4o.est`, `iv.p3.arm.{venture,hiring}.claude_haiku_4_5.r2`; `@tbl-ie-r2diff`, `@tbl-ie-arms-*` | 8.4 |
| IE17 (C14) | GPT-4o-mini shares similarly low, not interpreted | `@tbl-ie-arms-venture`, `@tbl-ie-arms-hiring` (`iv.p3.arm.{venture,hiring}.gpt_4o_mini.r2`, not quoted) | 8.4 |
| IE18 | Ceilings under M1: none in pools; of the matched hiring ceiling cells, Sonnet 4.5 thinking / deliberative remains one in all draws and o3-mini / SEU in some; GPT-4o cells no longer ceilings; o3-mini / neutral becomes one in some draws; γ0 above the frozen prior's central 95% interval in every new-model fit and in the primary fits for venture and matched | `iv.p3.ceiling.assessed`, `iv.p3.gamma0.m0_excursion`; IE `tbl-ie-ceiling`, `tbl-ie-prior`, Ceilings and Prior Influence; S section 12 (ceilings can appear) | IE-App |
| IE19 | Matched procurement data reused from venture; not independent corroboration | IE `#sec-ie-limits`; S section 2.2 | IE-App |

## Construct and interpretation (no number)

| # | Statement | Source | Sections |
|:--|:--|:--|:--|
| I1 (C10) | Measure is conformity to each arm's own stated probabilities under imposed utilities; not accuracy or outcome quality | R `#sec-what-measured`; D `#sec-motivation`; Review 1 disposition | Abs, 1, 3, 9, 10 |
| I2 (C10) | Anchoring departs from the latent-belief implementation; reason (Amendment 1) | P Amendment 1; D `#sec-measurement` | 1, 3 |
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
| M1 | Language models explored as decision-support tools for decisions under uncertainty in business, engineering and medicine | `liu2024` abstract (arXiv:2402.02392), read 2026-12-12 | 1 |
| M2 | Language models' choices between job candidates examined experimentally | `rozado2025` abstract (arXiv:2505.17049), read 2026-12-12 | 1 |
| M3 | Agents built on language models studied shopping on a user's behalf in a simulated web store | `cherep2025` abstract (arXiv:2509.25609), read 2026-12-12 | 1 |
| M4 | Ramsey: laws of probability as laws of consistency for partial belief, analogous to formal logic for full belief | `ramsey1931`, pp. 156–198 (author's comment; archive text checked) | 1 |
| M5 | Consistency is SEU consistency under analyst-fixed utilities and an "as if" relation; no causal claim | Author's comment of 2026-12-12; R `#sec-what-measured` (construct) | Abs, 1 |
| M6 | Logit terminology: conditional logit with one alternative-specific regressor; coefficient inversely proportional to the SD of the unobserved utility component; distinct from the decoding temperature sent with each API request | §3.2 (`eq-softmax`); `@tbl-arms` | 1 |
| M7 | SEU leaves the selection among tied maxima free (picking vs choosing); the softmax gives tied alternatives equal probability; tied maximizers count as maximizing | D line 39 ("ties can leave several choices admissible"); D line 405, predictive-check statistics ("Tied maximizers all count"); `ullmannmargalit1977` | 1, 3.2, 8.2 |
| M8 | The position-stable rule treats a cell that picks differently between tied maxima across orders as unstable; every arm's assessments tie the two best alternatives on some menus in each domain | D `#sec-display-ties` (`_display_evidence.qmd`: nonzero top-two ties for all six arms in venture/all and hiring/all); D `#sec-screening` (rule) | 1, 8.2 |

## Revisions of 2026-12-13 (brief section 13)

| # | Statement | Source | Sections |
|:--|:--|:--|:--|
| M9 | The size slope's sign was left open; a cognitive-load reading is a hypothesis | P line 160 (two-sided ROPE for `gamma_size`); D RQ6 ("A cognitive-load interpretation is a hypothesis … Its sign is left open") | 1, 7.5 |
| M10 | The slope is measured against a softmax that predicts a falling maximizer share at constant sensitivity; the observed pooled share did not fall from size two to eight | D RQ6 (mechanical decline); R `#sec-rq6`; `rv.{venture,hiring}.maximizer_*_size2`, `_size8` (quoted in 7.1) | 7.5 |
| M11 | Every menu has two contenders and larger menus add authored weak fillers; a softmax can represent setting fillers aside only through larger α; filler choices over-predicted in hiring | D `#sec-menus` (variant D recipe); §10 Model form (composition effects absorbed into α); K12 | 7.5 |
| M12 | Bini et al. study biases in experiments designed for human biases; outcome is departure from a normative answer | `bini2026` abstract (arXiv:2602.09362), read 2026-12-13 | 9 |
| M13 | The posterior places little probability on large arm-averaged instruction effects | R16/R17 (R `#sec-rq2`) | 9 |
| M14 | Under the answer-first format, non-reasoning arms gave their choice before any written reasoning | D response format; §4 Response format; `@tbl-arms` | 9 |
| M15 | Sonnet thinking − Sonnet: interval above zero in hiring, includes zero in venture (descriptive) | R14 (`rv.{venture,hiring}.sonnet.primary.est`) | 9 |

## Cited comparisons (one sentence each, §9 of the brief)

| Key | Statement | Basis | Section |
|:--|:--|:--|:--|
| `andrews2026` | Label-free evaluation from axiom compliance, SEU instantiation; this study measures a graded sensitivity instead | Brief 9.1 (abstract read) | 2 |
| `pal2025` | Stronger models sometimes less consistent with own confidences; here flagships more sensitive | Brief 9.1 (abstract read) | 2, 9 |
| `tak2026` | Thinking improves rationality; here reasoning-capable standing depends on domain | Brief 9.1 (abstract read) | 2, 9 |
| `bini2026` | Prompting for rational decisions reduces biases; here no instruction contrast detected | Brief 9.1 (abstract read) | 2, 9 |
