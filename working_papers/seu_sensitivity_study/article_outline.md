# Drafting Brief: arXiv Article on the SEU Sensitivity Study

Prepared 2026-11-13. This is the detailed outline for the drafting model. It records the organization the author
approved on 2026-11-13 and tells the drafter what each section must contain, where the material comes from, and
what must not be said. It contains no article prose.

## 0. Status

Approved by the author: arXiv category, framing, section plan, figure and table plan, placement of the robustness
material, relationship to the reports, the location of the article source, the reference list (2026-11-14) and
the AI-use statement (2026-11-14).

Built and checked on 2026-11-16: the article folder, the section stubs with every figure and table slot in place,
`paper/references_extra.bib`, the generated article tables, figures and values, and the exploratory
position-stable analysis (section 10). The article builds to HTML and to a 26-page PDF with no unresolved
reference and no missing character.

**Amended 2026-12-04** (section 11): the exploratory item-effects analysis (commits `9374f43`, `fa771c8`) was added
to the article after drafting, with the author's approval of a written proposal. Section 11 records what changed;
where it differs from sections 1–7, section 11 governs for the item-effects material.

Still open:

| Item | State | Affects |
|:--|:--|:--|
| Table layout in the PDF | A few wide generated tables wrap awkwardly; to be adjusted at typesetting time | Appearance only |
| Title | Two working titles in section 8.1; the first is in `paper.qmd` | Front matter |
| Data release | Host, DOI, licence, repository URL and tagged commit not yet chosen | Back matter (`[[MISSING]]` marker in place) |
| Table 2 (estimands) and Table 6 (claims) | Static tables for the drafter to write from the sources named in section 7 | §5 and §9 |
| Two bibliographic details | Volume and year of `wilcox2008`, end page of `harless1994` | Reference list |

## 1. The task

Write a self-contained article of about 11,500 words of main text, plus appendices, reporting the preregistered
SEU sensitivity study. The article will be posted to arXiv with primary category econ.EM and cross-lists cs.AI and
stat.AP. No journal has been chosen, so write a complete arXiv article that could later be shortened.

The primary readers are econometricians and decision theorists who know discrete-choice models and expected
utility but may not know how language-model APIs are used. The cross-list readers know language models but may not
know stochastic choice. Define terms from both sides on first use.

The article is **empirical-led**. The title, abstract and first page lead with what was found about the six model
arms. The measurement approach is explained as the means, not as the headline.

The completed results report is the source for every result. The article is a shorter, reorganized presentation of
that report. It is not a new analysis, and nothing in it may go beyond what the report and the preregistration
support.

Done means:

- every section in section 5 is drafted within about 15% of its word budget;
- every number comes from a generated value (section 3) and none is typed;
- every claim in section 4 appears once in the results, with its required qualifications next to it;
- all 26 named decisions are visible in the main text (Figure 3) and all appear in Appendix C;
- every deviation in Appendix A is disclosed;
- every citation is in the approved list or in `reports/references.bib`.

Return, besides the section files:

- a claims ledger: each empirical statement, its `rv` key or other source, and the section where it appears;
- a list of every place where a number, citation or fact was needed and not available. Mark these in the text as
  `[[MISSING: what is needed]]` and do not fill them from memory.

Do not run fits, call model providers, change analysis code or generated files, commit, or push.

## 2. Sources, in order of authority

Paths are relative to the repository root.

1. `applications/seu_sensitivity_study/PREREGISTRATION.md`: the 2026-10-08 clarification and Amendments 1–9
   control interpretation. Where the article's wording could differ from it, the preregistration wins.
2. `reports/applications/seu_sensitivity_study/02_results.qmd` (review draft 4, commit `1202c7d`): every result,
   qualification and limitation. Its Summary, Synthesis (`#tbl-claims`) and Limitations are the template for the
   article's claims.
3. `applications/seu_sensitivity_study/REVIEW_DISPOSITION_RESULTS_20261112.md`: wording decisions already made in
   three review rounds. Do not undo them.
4. `reports/applications/seu_sensitivity_study/01_study_design.qmd`: motivation (`#sec-motivation`), measurement
   (`#sec-measurement`), research questions (`#sec-questions`), materials (`#sec-procedure`), menus and screening
   (`#sec-menus`, `#sec-screening`), recovery evidence (`#sec-preparation`). Its included file `_evidence.qmd` has
   the arm settings (`#sec-evidence-settings`) and the frozen prompt templates (`#sec-evidence-templates`).
5. The methodology paper, arXiv 2607.11920v1, cited as `@helzner2026methodology`. Source in
   `working_papers/seu_sensitivity_methodology/paper/`.

## 3. Format and how numbers enter the text

**Layout.** `working_papers/seu_sensitivity_study/paper/paper.qmd` includes one stub per section from
`paper/sections/`. Each stub has its heading and label, a comment pointing to its brief, and its figure and table
slots. Draft inside the stubs and keep the labels. Paths written in a section file are relative to `paper/`,
the folder of the main document, and not to `paper/sections/`.

**Bibliography.** `reports/references.bib`, then `paper/references_extra.bib`, which holds the 60 approved
entries of section 9 under the keys listed there.

**Numbers.** Two generated files are loaded through `metadata-files`:

- `rv.*`, the results report's values (`reports/applications/seu_sensitivity_study/data/results_values.yml`),
  unchanged;
- `av.*`, the article's values (`paper/data/article_values.yml`): `av.design` (counts, caps, consequence labels),
  `av.screen` (the domain screen), `av.recovery` (recovery coverage counts), `av.instructions` (the verbatim
  choice instructions), `av.observed` (observed choices by arm and domain), `av.robustness` (how many decisions
  keep their label under the full-menu checks) and `av.resampling` (the exploratory analysis).

Quote a value as `{{< meta rv.KEY >}}` or `{{< meta av.KEY >}}`. The numbers printed in this brief are for
orientation only and must not be copied into the article. If a needed number is in neither file, write
`[[MISSING: what is needed]]`.

- In `rv.matched_rq5`, keys ending `_venture` refer to matched **procurement** and keys ending `_hiring` to
  matched hiring.
- A quoted value is parsed as Markdown, so a value that begins with `>` loses that sign: `>0.999` prints as
  `0.999`. This affects the `ppos`, `pneg` and `same_sign` keys in `rv`. Do not quote those; point to the table.
- The one number that is in neither file is the excluded insurance domain's screening value (0.052), a frozen
  preregistration constant that may be typed.

**Generated files.** `paper/_generated/*.qmd`, `paper/data/*` and `paper/figures/*` are written by
`python -m analysis.study_article_evidence --write` and must not be edited. The results report's includes in
`reports/applications/seu_sensitivity_study/_results/` are reused by path and are not changed by anything here.

**Checks.** Run from the repository root, in the `seu-sensitivity` conda environment:

- `python -m analysis.study_article_evidence --check` regenerates the article outputs in memory and requires
  identical files;
- `python -m pytest applications/seu_sensitivity_study/tests/test_study_article_evidence.py` requires that every
  quoted key resolves, every include exists, no quoted value is altered by Markdown, and the prose contains no
  number outside a short list of design constants. Text inside `[[MISSING: ...]]` and HTML comments is ignored;
- `~/opt/quarto-1.11.9/bin/quarto render paper.qmd --to pdf` (or `--to html`), from `paper/`, builds the article.
  The PDF uses LuaLaTeX from TinyTeX with the New Computer Modern fonts, set in `paper.qmd`, because some reused
  tables contain Greek letters and combining accents.

arXiv limits abstracts to 1,920 characters.

## 4. The story and the claims

**Story.** Six language-model configurations first stated probabilities for three ordered outcomes of each
synthetic alternative, then chose from menus of those alternatives. About 92% of choices picked an alternative
with the highest expected utility implied by the arm's own probabilities, but how sharply choices tracked those
probabilities differed by arm. Within each vendor the flagship arm was 2 to 3.3 times as sensitive as the small
arm, in both domains, under every check that kept the full menu set. The reasoning-capable arms had no fixed
standing: at or below GPT-4o in venture, above it in hiring. Naming the SEU objective or asking for step-by-step
thought produced no detected change, which leaves instruction effects unresolved. Two results limit this: the
preregistered position-stable subset did not confirm sign stability, and arms repeated their choice across
reversed presentations more often than the independent-choice model predicts. The measure is consistency with an
arm's own stated assessments under imposed utilities, not accuracy or outcome quality.

**Claims.** "Status" is the preregistered status of the evidence.

| # | Claim | Status | Main `rv` keys | Must be stated with |
|:--|:--|:--|:--|:--|
| C1 | Conformity is high in absolute terms; arms differ in the minority of choices below their own assessed maximum | Counts, no model | `venture.maximizer_venture`, `hiring.maximizer_hiring` | These are counts against each arm's own assessments |
| C2 | Flagship is more sensitive than small within each vendor, in both domains | 4 detections | `{venture,hiring}.rq1_openai_flagship_minus_small.ratio`, `{venture,hiring}.rq1_anthropic_flagship_minus_small.ratio` | "Under the full-menu, one-at-a-time checks"; position-stable result (C8); repetition flags; cannot isolate scale |
| C3 | GPT-4o-mini and Haiku 4.5 are less sensitive than GPT-4o in both domains | 4 detections, 2 of them duplicates of C2 | `…rq1_gpt_4o_mini_minus_gpt_4o.ratio`, `…rq1_claude_haiku_4_5_minus_gpt_4o.ratio` | The GPT-4o-mini rows restate the OpenAI rows of C2 with the sign reversed; signs reverse in the position-stable subset |
| C4 | The standing of o3-mini, Sonnet 4.5 and Sonnet 4.5 thinking relative to GPT-4o depends on the domain | Mixed RQ1 decisions; RQ4 descriptive | `…rq1_o3_mini_minus_gpt_4o.*`, `…rq1_claude_sonnet_4_5_minus_gpt_4o.*`, `…rq1_claude_sonnet_4_5_thinking_minus_gpt_4o.*`, `rq4.rq1_sign_disagree`, `rq4.orderings_agree` | Two deliberately chosen domains; arms are configured treatments, not "reasoning" as a cause; the venture label changes listed in §8.1 |
| C5 | No instruction contrast was detected | 4 non-detections | `…rq2_seu_maximizing_minus_neutral.*`, `…rq2_deliberative_minus_neutral.*` | Unresolved, not equivalence; arm-specific effects not excluded; answer-first format and output caps; SEU instruction leaves utilities to the arm |
| C6 | Hiring is more sensitive than matched procurement for GPT-4o, GPT-4o-mini and Haiku 4.5 | 3 detections of 6 | `matched_rq5.rq5_*_hiring_minus_procurement.*` | GPT-4o: ceiling cells, presentation 1, repetition flags. GPT-4o-mini: scale-dependent under Amendment 6. Haiku 4.5: none. No mechanism is identified |
| C7 | The menu-size slope is positive in both domains | 2 detections | `{venture,hiring}.rq6_gamma_size.*` | Provisional: one slope per pool against arm-specific patterns, trend flags, not reproduced in the position-stable subset, missingness in large menus |
| C8 | The preregistered position-stable subset did not confirm sign stability | Preregistered robustness analysis, run after results were known | `{venture,hiring}.stable_changed`, `…stable_menus`, `…stable_unanimous`, each estimand's `.stable` | Outcome-selected, mostly unanimous menus, one balancing draw; neither a correction nor evidence of bias |
| C9 | The independent-choice model understates same-item repetition; other predictive discrepancies point the same way | Descriptive checks | `…repetition_*`, `…repetition_*_band`, `…flags_trend_pct`, `matched_rq5.supremum_cells` | Intervals may be too narrow; flags are not tests; no cause identified |
| C10 | The study measures assessment-conditioned conformity, using expected utilities anchored to stated probabilities instead of the methodology paper's latent-belief map | Design | — | Internal consistency only; the reason for anchoring (Amendment 1) |

The family count goes in the abstract and the introduction: `n.detected` of `n.decisions` named decisions,
`n.detected_distinct` of `n.distinct` distinct comparisons, no multiplicity adjustment.

## 5. Rules for every section

**Decision language.**

- A detection requires that the central 90% interval excludes zero and that the median lies outside the ROPE.
  Anything else is "not detected", which means unresolved. Never write "no effect", "no difference",
  "equivalent", "small" (of an effect) or "absent" for a non-detection.
- Amendment 3 prohibits presenting a detected contrast in isolation. Whenever detections are summarized, the size
  of the family is stated nearby.
- Descriptive analyses (RQ3, RQ4, the Sonnet pair, the assessment scale, all sensitivity fits, the position-stable
  subset, ceiling diagnostics, predictive checks) never add, cancel or replace a decision. A changed label in a
  sensitivity fit is an annotation, for example "prior-sensitive under prior H".
- Robustness is always worded as "under the full-menu, one-at-a-time checks". No combination of checks was fitted.
- The two OpenAI flagship-minus-small detections restate the two GPT-4o-mini detections. Count them as one finding
  per pool.
- The matched fit's size slope is a sensitivity estimate, not a 27th decision.

**Construct language.**

- Sensitivity measures how closely choices follow the arm's own stated probabilities under the analyst's
  utilities (0, 0.5, 1). It is decision quality in an internal-consistency sense only.
- Never write that an arm is "more rational", "better at decisions", "more accurate" or "smarter", and never
  present a ranking of models. Each arm is compared against its own assessments, so two arms may be held to
  different benchmarks on the same menu.
- A ratio is a ratio of geometric-mean sensitivities. A ratio of 2 doubles the log odds for a given
  expected-utility gap. It is not a ratio of how often the best alternative is chosen.
- The size slope multiplies α. It is not a gain in the probability of choosing the best alternative.

**Treatments.**

- Arms are configured systems: endpoint, decoding, output cap, thinking budget. No contrast isolates scale or
  reasoning. The two Sonnet arms share an endpoint but differ in thinking budget and temperature. The OpenAI
  reasoning comparison changes the endpoint.
- Date the claims: these endpoints, collected on 2026-10-10.

**Vocabulary.** Define once and keep.

| Term | Use |
|:--|:--|
| arm | A model with fixed request settings. Introduce as "model configuration (arm)". |
| domain | Venture or hiring (the report's "pool"). |
| task | Matched procurement or matched hiring. |
| instruction | Neutral, SEU, deliberative (not "prompt condition"). |
| cell | One arm under one instruction in one domain or task. |
| presentation | One of the two display orders of a menu. |
| sensitivity | The softmax parameter α. "Conformity" is the construct; "sensitivity" is the parameter. |
| detected / not detected | Only in the preregistered sense. |

**Economy.** The report repeats its conclusions several times. In the article each result is stated once in §7,
qualified in the same paragraph, and brought together once in §9 through Table 6. The introduction and abstract
give the findings in brief. Operational history goes to Appendix A.

**Citations.** Only keys in `reports/references.bib` or the approved list in section 9. Describe a cited paper
only as far as its entry in section 9 supports, or read its abstract first.

## 6. Section-by-section brief

Sources marked R are anchors in `02_results.qmd`; D are anchors in `01_study_design.qmd`; P is the
preregistration.

### Abstract (at most 1,920 characters)

Content, in this order: the design in one sentence; C1; C2 with the range of the four ratios and the phrase
about full-menu checks; C4; C5 as unresolved; the family count; C8 and C9 in one sentence each; the construct
sentence. C6 and C7 get one clause between them if space allows.

### §1 Introduction (1,000 words)

Purpose: give the question, the answer and its limits on the first page.

1. The problem: language models are asked to choose under uncertainty, and an answer key is often unavailable,
   contested or confounded with luck (D `#sec-motivation`).
2. The question: do a model's choices follow from the probabilities it states itself?
3. What was done, in three or four sentences.
4. Findings: C1 to C5 with numbers, C6 and C7 in one sentence, the family count.
5. Limits: C8, C9 and the construct boundary (C10).
6. Relation to `@helzner2026methodology`: the study applies its SEU-sensitivity measure and departs from its
   latent-belief implementation. One sentence on why; the detail is in §3.
7. What the article adds, as a short list: the preregistered comparison with the full family reported; the model
   checks that qualify it; public release of data, inputs and chains.

### §2 Related work (600 words)

Four paragraphs, using section 9:

1. Language models as economic and decision-making agents.
2. Agreement between what a model says and what it does, and the quality of stated probabilities.
3. Human precedents in economics: elicited probabilities used with choice data; whether people best-respond to
   their own stated beliefs; consistency with utility maximization as a measure of decision quality.
4. Stochastic choice models, to place the softmax (existing keys `luce1959`, `mcfadden1974`, `train2009`,
   `hey1994`, plus the approved additions).

Close with what differs here: the benchmark is each arm's own stated probabilities, the measure is graded, and
the decision family and checks were fixed before collection.

### §3 The measure (1,200 words)

Sources: R `#sec-what-measured`, `#sec-reading`; D `#sec-measurement`; P Amendment 1.

- 3.1 Anchored expected utility: the η equation with utilities (0, u, 1), u = 0.5; the same η under all three
  instructions for an arm and domain.
- 3.2 Choice model: the softmax with the size term, the cell equation, the priors. State the two consequences:
  log odds equal α times the expected-utility gap; α is not the probability of choosing the best alternative.
- 3.3 Reading α: the 0-to-1 normalization; Table 3 with one worked sentence (`illus.venture_claude_haiku_4_5.p05`
  against `illus.venture_gpt_4o.p05`). Say that Table 3 is an added illustration and carries no decision. One
  sentence separating α from the providers' sampling temperature.
- 3.4 Relation to the methodology paper: its Proposition 3.1 identifies α when η is fixed. Amendment 1: with 60
  items and 32 embedding dimensions the latent belief map could rescale expected-utility contrasts while α
  rescaled inversely, leaving the likelihood unchanged. Anchoring removes that freedom and changes the estimand.
- 3.5 What anchoring costs: stated probabilities are treated as fixed data and their uncertainty is not
  propagated; the utilities are imposed and the midpoint is a substantive assumption; each arm is judged against
  its own assessments (D "The Substantive Cost of Anchoring").

### §4 Design (1,200 words)

Sources: D `#sec-procedure`, `#sec-menus`, `#sec-screening`, `_evidence.qmd`; R `#sec-what-measured`.

- Materials: two domains of 60 synthetic alternatives each (36 primary and 24 matched), three ordered
  consequences per domain, templated profiles with mixed evidence.
- Domain screen: the prespecified embedding screen and the exclusion of the insurance domain before collection.
  Say that the screen concerns how predictable the assessments are, not decision quality.
- Arms: Table 1.
- Procedure: Figure 1. Assess once under a neutral prompt; later, in separate requests, choose under three
  instructions with the arm's own numbered assessments displayed.
- Instructions: quote the three wordings from the frozen templates. State that the SEU instruction does not
  supply the analyst's utilities.
- Response format: answer first, then explanation, under short output caps for the non-reasoning arms.
- Menus: 140 per domain (100 primary, 40 matched), sizes 2, 4, 6 and 8 with 35 each, two contenders plus weak
  fillers, each menu shown twice with the second order reversed.
- Matched tasks: 24 merit keys, 40 paired menus per task.
- Totals: 36 cells, 280 requests per cell, `collection.records` requests.

### §5 Preregistered analysis (900 words)

Sources: R `#sec-reading`, `#sec-decision-rule`; D `#sec-questions`, `#sec-decisions`, `#sec-preparation`; P.

- Timeline: frozen 2026-09-06; Amendments 1 to 9 and the 2026-10-08 clarification all before collection.
  Appendix F maps them.
- Estimands: Table 2. Equal-weight averages of realized cell log sensitivities (Amendment 5); the ratio of
  geometric means in one or two sentences, with the worked example moved to Appendix E.
- Decision rule: the equation, the ROPE values, where the rule comes from (`kruschke2013`, `kruschke2018`,
  `makowski2019`), that it is more permissive than the HDI-plus-ROPE rule, and that it has no equivalence outcome.
- Family: 26 named, 24 distinct, no multiplicity adjustment, every member reported.
- Descriptive analyses: the list from R "What Is Descriptive".
- Fit plan: 24 fits (15 base, 9 prior variants), one aspect changed at a time, plus the position-stable
  robustness analysis.
- Checks: posterior predictive checks (Amendment 8) and ceiling diagnostics (Amendment 7).
- Recovery evidence, one paragraph: production-geometry recovery under the fitted model, with its coverage
  counts and its limits (40 coupled seed clusters, not a formal calibration, no simulation-based calibration for
  the anchored model, no bearing on whether the model describes real choices).

### §6 Data and estimation (400 words)

Sources: R `#sec-conduct`, `#sec-estimation`. Keys: `collection.*`, `fits.*`, `n.fits`.

- Collection on 2026-10-10 through batch interfaces; resolved and unresolved counts; all unresolved responses in
  menus of six or eight; no response repaired, imputed or recollected.
- Sampler settings and gates; all planned fits passed.
- One sentence each, pointing to Appendix A: the replacement batch, the failed venture sampler attempts, the two
  machines.
- Passing the gates shows the posterior was computed reliably. It does not show the model fits (§8.3).

### §7 Results (2,750 words)

**7.1 Observed choices (350).** R `#sec-observed`. Table 4. Maximizer shares pooled and by arm (C1). The pooled
share is not lower at size eight than at size two (`…maximizer_*_size2`, `…_size8`), while by arm the venture
pattern differs: it falls for Haiku 4.5 and GPT-4o-mini and rises for o3-mini and both Sonnet arms. Matched
hiring is near the ceiling for several arms.

**7.2 Model arms (900).** R `#sec-rq1`, `#sec-rq4`, `#sec-sonnet`. Figures 2 and 3.

1. Within vendor (C2): four ratios.
2. Small arms against GPT-4o (C3), noting the sign-reversal duplicate.
3. Domain dependence (C4): the three arms, each with its venture and hiring ratio and decision.
4. RQ4, descriptive: named and distinct counts of contrasts that differ between domains
   (`rq4.rq1_differences_excluding_zero`, `…_distinct`), sign disagreements, `rq4.orderings_agree`; magnitudes
   are larger in venture even where signs agree.
5. The Sonnet pair (Amendment 9), descriptive: `{venture,hiring}.sonnet.primary.*`; the venture estimate is not
   stable across fit variants.
6. Qualifications in the same subsection: every RQ1 row has a contributing cell with a repetition flag; the
   label changes are listed in §8.1; configured treatments.

**7.3 Instructions (450).** R `#sec-rq2`, `#sec-rq3`.

- The four ratios (C5). The hiring SEU interval just excludes zero while its median is inside the ROPE: not a
  detection.
- As a description of the posterior only: the upper ends of the four intervals lie near or below 1.25.
- RQ3: no arm-by-instruction difference-in-differences is sign-resolved (`…dids_excluding_zero`), several
  intervals remain wide (`…widest_did`), and `sigma_cell` is a prior-regularized scale
  (`venture.sigma_cell_prior_H`).
- Limits: the probabilities are displayed in the choice prompt, so an SEU-instruction effect could be explicit
  calculation; the deliberative instruction ran under the answer-first format and output caps.

**7.4 Task context (650).** R `#sec-rq5`, `#sec-ceiling`, `#sec-assessment-scale`.

- Three detections and three non-detections (C6), each detection with its own qualification.
- Ceiling cells: what the diagnostic is, `matched_rq5.supremum_cells`, why the GPT-4o upper range reflects the
  prior and pooling. The likelihood-slice figure is in Appendix E.
- Assessment scale (Amendment 6): what the transformation does and the three rows that change descriptively.
  Neither scale is the correct one.
- What a task difference means: the same arm's choices track its own assessments more closely under one framing.
  It does not identify a fairness concern or a mechanism.

**7.5 Menu size (400).** R `#sec-rq6`. Figure 6.

- The two slopes (C7) and what a slope means.
- The four qualifications, in the report's order.
- The decision stands under the rule; the evidence for a general increase is provisional.

### §8 Robustness and model adequacy (1,500 words)

**8.1 One-at-a-time checks (400).** R `#sec-sensitivity`, `#sec-presentation`. Figure 4.

- Presentation-only fits: what they remove, that they halve the data, and the label changes.
- Utility midpoint 0.35 and 0.65: the one primary label that changes.
- Priors L, H and S: sizes of the shifts (`prior.max_shift_*`, `prior.max_width_*`) and the labels that change
  under H.
- A changed label is an annotation. Gaining or losing a detection in a half-data fit is not evidence of a
  difference between presentations.

**8.2 Position-stable subset (500).** R `#sec-stable`. Table 5.

- What was prespecified and why; that the two fits were authorized and run after the other results were known,
  with every specification element frozen before collection.
- What the subset contains: `collection.stable_everywhere_*`, `…stable_menus`, `…stable_retention`,
  `…stable_unanimous`.
- What it shows (C8): `…stable_changed` and the named changes.
- The two readings, kept apart: the prespecified reading (not robust to this check, reported as found) and what
  kind of check it is (selected on the outcome, mostly unanimous menus, conditional on one balancing draw).
- Exploratory paragraph, labelled exploratory and kept separate from the two readings: repeated balancing draws
  and an all-eligible fit, reported whatever they show, with one table in Appendix D. The specification is
  `applications/seu_sensitivity_study/EXPLORATORY_POSITION_STABLE_RESAMPLING_20261114.md`; what to report is in
  section 10 of this brief. State that the analysis was added after all other results were known, that it adds
  no decision, and that the draws share most menus and are not independent replicates.

**8.3 Predictive checks (600).** R `#sec-checks`. `@tbl-repetition-summary`, Figure 5.

- Same-item repetition (C9): the four observed fractions with their predictive intervals, the number of flagged
  cells, why it is not position repetition, and the consequence for interval width.
- Maximizer shares under-predicted in venture and matched procurement; filler choices over-predicted in hiring.
- Size trends: the flagged shares against the roughly one in ten expected by chance; the venture excess and the
  pool-level patterns are the clearer signals.
- Display position: one paragraph; the figure is in the supplement.
- Missingness is not modelled. Flags are not multiplicity-controlled tests, and their absence would not establish
  adequacy.

### §9 Discussion (1,200 words)

Sources: R `#sec-synthesis`. Table 6. Merge the report's four audience subsections into one discussion.

1. What holds and under which checks: Table 6 and two or three sentences. Do not restate the numbers.
2. How to read the arm differences: against each arm's own assessments; not a ranking; cannot separate scale
   from training or deployment differences.
3. Instructions: naming the standard did not detectably change conformity, which was already high, and the
   instruction left the values of the outcomes to the arm.
4. Context dependence: domain and task results together.
5. What the checks say about the model: choices are more concentrated on the assessed best alternative on most
   menus, with departures on fewer menus, than a single-sensitivity softmax implies. Name the extensions as
   proposals, not established mechanisms: item or menu effects, a mixture of near-deterministic and noisy choice,
   position terms, arm-specific size slopes.
6. Three lessons for measurement without an answer key, one sentence each: a robustness check that selects on the
   outcome measures something different; ceiling diagnostics show when a finite posterior is set by the prior;
   sampler gates and predictive checks answer different questions.
7. Future designs: eliciting utilities, estimating the midpoint, more domains.

### §10 Limitations (500 words)

Source: R `#sec-limitations`. Keep all ten items, each in one or two sentences: construct; assessments treated as
fixed; model form; size effect; ceilings; retention; domains and materials; treatments; multiplicity; computation
and provenance.

### §11 Back matter (200 words)

Availability (section 8.2), acknowledgements, AI-use statement (section 8.3).

## 7. Figures, tables, appendices and supplement

All slots below are already in the section stubs. Report figures and tables are reused by path from
`reports/applications/seu_sensitivity_study/`; article items are generated into `paper/figures/` and
`paper/_generated/`. Figure captions in the stubs are the results report's captions, or provisional for the two
new figures, and may be revised.

| Item | Label | Source | Section |
|:--|:--|:--|:--|
| Figure 1: assess, then choose | `@fig-design` | `paper/figures/article_design.png` | §4 |
| Figure 2: cell sensitivities | `@fig-cells` | `figures/results_cells.png` | §7.2 |
| Figure 3: all 26 decisions | `@fig-decisions` | `figures/results_decisions.png` | §7.2; required in main text |
| Figure 4: label of each decision under each check | `@fig-robustness` | `paper/figures/article_robustness.png` | §8.1 |
| Figure 5: same-item repetition | `@fig-repetition` | `figures/results_repetition.png` | §8.3 |
| Figure 6: maximizer share and regret by size | `@fig-size` | `figures/results_size.png` | §7.5 |
| Table 1: arms and request settings | `@tbl-arms` | `_generated/arms.qmd` | §4 |
| Choice instructions, verbatim | `@tbl-instructions` | `_generated/instructions.qmd` | §4 |
| Table 2: estimands and decision family | `@tbl-estimands` | To be written from D `#sec-questions` | §5 |
| Table 3: α as two-alternative choice probabilities | `@tbl-illustration` | `_results/illustration.qmd` | §3 |
| Table 4: observed choices by arm and domain | `@tbl-observed` | `_generated/observed.qmd` | §7.1 |
| Table 5: position-stable summary (preregistered, seed 42) | `@tbl-stable-summary` | `_generated/stable_summary.qmd` | §8.2 |
| Same-item repetition summary | `@tbl-repetition-summary` | `_generated/repetition_summary.qmd` | §8.3 |
| Table 6: claims, checks held, qualifications | `@tbl-claims` | To be adapted from R `#tbl-claims`, with the changes in section 10 | §9 |
| Label changes under the full-menu checks | `@tbl-label-changes` | `_generated/label_changes.qmd` | Appendix D |
| Exploratory balancing draws | `@tbl-resampling-venture`, `@tbl-resampling-hiring`, `@tbl-resampling-subsets` | `_generated/resampling.qmd` | Appendix D |
| Prompt templates | — | `_generated/templates.qmd` | Appendix B |

The earlier plan had one table for the position-stable and repetition summaries; they are now two tables.

Appendices in the PDF:

- **A. Conduct and deviations.** Replacement batch; failed venture sampler attempts (`attempts.*`); two machines;
  memory-bounded report substitutions; position-stable fits run after results; the added illustration table. R
  `#sec-conduct`.
- **B. Prompt templates.** From `_evidence.qmd#sec-evidence-templates`.
- **C. Complete decision tables.** `decisions_venture.qmd`, `decisions_hiring.qmd`, `decisions_matched.qmd`.
- **D. Sensitivity analyses.** `results_sensitivity.png`; `stable.qmd`; the label-change rows of the presentation,
  utility and prior tables; the exploratory table if run.
- **E. Model and estimation.** Priors; the worked geometric-mean example; `fits.qmd`; recovery summary;
  `results_slices.png` and `ceiling.qmd`.
- **F. Amendment map.** R "Protocol Map".

Online supplement, cited at a tagged commit: the results report and the design report in full, the
preregistration, `data/results_evidence.json`, per-cell observed and α tables, additive companions, RQ3 and RQ4
tables, predictive-check flag counts, `results_positions.png`, and the provenance table.

## 8. Front and back matter

### 8.1 Title

Working titles, for the author to choose or replace:

- "Do Language Models Act on Their Own Stated Probabilities? A Preregistered Study of Expected-Utility Sensitivity
  in Six Model Configurations"
- "Flagship Language Models Follow Their Own Stated Probabilities More Closely Than Small Ones: A Preregistered
  Study of Subjective Expected Utility Sensitivity"

Author: Jeff Helzner, sole author.

### 8.2 Availability (approved wording, from the results report)

The analysis code, Stan models, preregistration, design and results reports, and the compact results supplement
are in the project repository. The response-level collection records, prepared Stan inputs, and posterior chains
are released publicly with the article. The host, DOI and licence are to be supplied by the author.

### 8.3 AI-use statement (approved by the author 2026-11-14)

> Generative AI tools were used throughout this project, mainly Claude Opus 5.5 and occasionally Claude Fable 5.2
> and OpenAI models. They helped write and test the collection pipeline and the analysis code, and helped draft
> and revise the preregistration amendments, the design and results reports, and this article. One review of the
> results report was the author's own. The reviews described in the project records as independent reviews were
> carried out by AI models working in separate sessions, not by human referees; one of them identified the
> identification problem that led to Amendment 1. The author directed the work, made or approved every design,
> analysis and reporting decision, authorized each data collection and each model fit, and is solely responsible
> for the content. No AI tool is an author. The language models studied as experimental subjects are listed in
> Table 1.

## 9. Reference list (approved by the author 2026-11-14)

How these were checked on 2026-11-13: every arXiv item was looked up in the arXiv API by identifier or exact
title, and every journal item in Crossref; title, authors and date were compared with the record. "Abstract read"
means the abstract was read for this brief. For the other items only the bibliographic record was checked, so the
one-line description is a guide and the drafter must read the abstract before characterizing the paper. Conference
venues were not confirmed, so those items are cited by arXiv identifier. BibTeX keys are in the first column; the
entries are in `paper/references_extra.bib`.

### 9.1 Core (recommended)

**Language models as economic and decision-making agents**

| Key | Reference | Identifier | Note |
|:--|:--|:--|:--|
| `horton2023` | Horton, Filippas, Manning. Large Language Models as Simulated Economic Agents: What Can We Learn from Homo Silicus? | arXiv:2301.07543 | Language models as stand-ins for economic agents. The current arXiv record has three authors. |
| `chen2023` | Chen, Liu, Shan, Zhong (2023). The emergence of economic rationality of GPT. PNAS 120(51). | doi:10.1073/pnas.2316205120; arXiv:2305.12763 | Revealed-preference consistency of GPT in budget experiments. |
| `mei2024` | Mei, Xie, Yuan, Jackson (2024). A Turing test of whether AI chatbots are behaviorally similar to humans. PNAS 121(9). | doi:10.1073/pnas.2313925121 | Behavioral games played by chatbots. |
| `raman2024` | Raman, Lundy, Amouyal, Levine, Leyton-Brown, Tennenholtz (2024). STEER: Assessing the Economic Rationality of Large Language Models. | arXiv:2402.09552 | A benchmark of elements of economic rationality. |
| `ross2024` | Ross, Kim, Lo (2024). LLM economicus? Mapping the Behavioral Biases of LLMs via Utility Theory. | arXiv:2408.02784 | Utility-theoretic measurement of behavioral biases. |
| `jia2024` | Jia, Yuan, Pan, McNamara, Chen (2024). Decision-Making Behavior Evaluation Framework for LLMs under Uncertain Context. | arXiv:2406.05972 | Risk and probability-weighting behavior under uncertainty. |
| `mazeika2025` | Mazeika, Yin, Tamirisa, et al. (11 authors) (2025). Utility Engineering: Analyzing and Controlling Emergent Value Systems in AIs. | arXiv:2502.08640 | Abstract read. Coherence of preferences is reported to emerge with scale. Consonant with C2, but a different construct. |
| `bini2026` | Bini, Cong, Huang, Jin (2026). Behavioral Economics of AI: LLM Biases and Corrections. | arXiv:2602.09362 | Abstract read. Bias experiments across model versions and scales; reports that prompting for rational decisions reduces biases. Compare with C5. |
| `tak2026` | Tak, Banayeeanzade, Bolourani, et al. (8 authors) (2026). Sparks of Rationality: Do Reasoning LLMs Align with Human Judgment and Choice? | arXiv:2601.22329 | Abstract read. Reports that deliberate "thinking" improves rationality and moves models toward expected-value maximization. Compare with C4 and C5. |
| `andrews2026` | Andrews (2026). Revealed Rationality: Label-Free Evaluation and Regularization from Representation Theorems. | arXiv:2608.05015 | Abstract read. Label-free evaluation from axiom compliance, with a subjective-expected-utility instantiation. The closest conceptual neighbor; posted a month after the methodology paper. |

**Agreement between statements and choices; stated probabilities**

| Key | Reference | Identifier | Note |
|:--|:--|:--|:--|
| `pal2025` | Pal, Kitanovski, Liang, Potti, Goldblum (2025). Knowing What You Know Is Not Enough: Large Language Model Confidences Don't Align With Their Actions. | arXiv:2511.13240 | Abstract read. An "action-belief gap"; stronger, better calibrated models are sometimes less consistent. Compare with C2. |
| `gu2025` | Gu, Wang, Han (2025). Alignment Revisited: Are Large Language Models Consistent in Stated and Revealed Preferences? | arXiv:2506.00751 | Abstract read. Divergence between stated principles and contextual choices. |
| `fluri2023` | Fluri, Paleka, Tramèr (2023). Evaluating Superhuman Models with Consistency Checks. | arXiv:2306.09983 | Evaluation without ground truth through logical consistency. |
| `paleka2024` | Paleka, Sudhir, Alvarez, Bhat, Shen, Wang, Tramèr (2024). Consistency Checks for Language Model Forecasters. | arXiv:2412.18544 | Consistency of probability forecasts. |
| `tian2023` | Tian, Mitchell, Zhou, Sharma, Rafailov, Yao, Finn, Manning (2023). Just Ask for Calibration: Strategies for Eliciting Calibrated Confidence Scores from Language Models Fine-Tuned with Human Feedback. | arXiv:2305.14975 | Verbalized probabilities and their calibration. |
| `xiong2023` | Xiong, Hu, Lu, Li, Fu, He, Hooi (2023). Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs. | arXiv:2306.13063 | Confidence elicitation methods compared. |
| `kadavath2022` | Kadavath, Conerly, Askell, et al. (36 authors) (2022). Language Models (Mostly) Know What They Know. | arXiv:2207.05221 | Calibration of model self-assessment. |

**Display order and reasoning instructions**

| Key | Reference | Identifier | Note |
|:--|:--|:--|:--|
| `pezeshkpour2023` | Pezeshkpour, Hruschka (2023). Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions. | arXiv:2308.11483 | Order sensitivity among listed options. |
| `zheng2023` | Zheng, Zhou, Meng, Zhou, Huang (2023). Large Language Models Are Not Robust Multiple Choice Selectors. | arXiv:2309.03882 | Selection bias toward option positions or labels. |
| `yin2025` | Yin, Vardi, Choudhary (2025). Fragile Preferences: A Deep Dive Into Order Effects in Large Language Models. | arXiv:2506.14092 | Abstract read. Order effects in résumé comparisons; preferences classified as robust, fragile or indifferent. Relevant to §8.2 and §8.3. |
| `kojima2022` | Kojima, Gu, Reid, Matsuo, Iwasawa (2022). Large Language Models are Zero-Shot Reasoners. | arXiv:2205.11916 | Origin of the step-by-step instruction. |
| `sprague2024` | Sprague, Yin, Rodriguez, et al. (10 authors) (2024). To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning. | arXiv:2409.12183 | Where step-by-step instructions help. |

**Human precedents in economics**

| Key | Reference | Identifier | Note |
|:--|:--|:--|:--|
| `manski2004` | Manski (2004). Measuring Expectations. Econometrica 72(5), 1329–1376. | doi:10.1111/j.1468-0262.2004.00537.x | Elicited subjective probabilities as data for choice analysis. |
| `delavande2008` | Delavande (2008). Pill, Patch, or Shot? Subjective Expectations and Birth Control Choice. International Economic Review 49(3), 999–1042. | doi:10.1111/j.1468-2354.2008.00504.x | Elicited probabilities combined with choices in a discrete-choice model. |
| `nyarko2002` | Nyarko, Schotter (2002). An Experimental Study of Belief Learning Using Elicited Beliefs. Econometrica 70(3), 971–1005. | doi:10.1111/1468-0262.00316 | Stated beliefs against actions in games. |
| `costagomes2008` | Costa-Gomes, Weizsäcker (2008). Stated Beliefs and Play in Normal-Form Games. Review of Economic Studies 75(3), 729–762. | doi:10.1111/j.1467-937x.2008.00498.x | People often fail to best-respond to their own stated beliefs. |
| `rutstrom2009` | Rutström, Wilcox (2009). Stated beliefs versus inferred beliefs: A methodological inquiry and experimental test. Games and Economic Behavior 67(2), 616–632. | doi:10.1016/j.geb.2009.04.001 | Stated against inferred beliefs. |
| `wolff2024` | Wolff, Folli (2024). Why is belief–action consistency so low? The role of belief uncertainty. Journal of Economic Behavior & Organization 227, 106722. | doi:10.1016/j.jebo.2024.106722 | Recent work on belief–action consistency and belief uncertainty. |
| `choi2014` | Choi, Kariv, Müller, Silverman (2014). Who Is (More) Rational? American Economic Review 104(6), 1518–1550. | doi:10.1257/aer.104.6.1518 | Consistency with utility maximization as a measure of decision-making quality. |

**Stochastic choice** (in addition to `luce1959`, `mcfadden1974`, `train2009`, `hey1994`, `mckelvey1995`, `bruhin2010`)

| Key | Reference | Identifier | Note |
|:--|:--|:--|:--|
| `harless1994` | Harless, Camerer (1994). The Predictive Utility of Generalized Expected Utility Theories. Econometrica 62(6), 1251–1289. | doi:10.2307/2951749 | Error models in tests of expected utility. End page not returned by Crossref. |
| `loomes1995` | Loomes, Sugden (1995). Incorporating a stochastic element into decision theories. European Economic Review 39(3–4), 641–648. | doi:10.1016/0014-2921(94)00071-7 | Alternative stochastic specifications. |
| `wilcox2008` | Wilcox (2008). Stochastic models for binary discrete choice under risk: A critical primer and econometric comparison. Research in Experimental Economics, pp. 197–292. | doi:10.1016/s0193-2306(08)00004-5 | Year and volume (12) not returned by Crossref; confirm on the publisher page. |
| `apesteguia2018` | Apesteguia, Ballester (2018). Monotone Stochastic Choice Models: The Case of Risk and Time Preferences. Journal of Political Economy 126(1), 74–106. | doi:10.1086/695504 | Cautions about random-utility models applied to utility differences. |

### 9.2 Optional (bibliographic record checked; use only where a sentence needs them)

| Key | Reference | Identifier |
|:--|:--|:--|
| `seror2024` | Seror (2024). The Moral Mind(s) of Large Language Models. Abstract read: revealed-preference rationality test on moral dilemmas. | arXiv:2412.04476 |
| `liu2024` | Liu, Fu, Yogatama, Neiswanger (2024). DeLLMa: Decision Making Under Uncertainty with Large Language Models. | arXiv:2402.02392 |
| `aher2022` | Aher, Arriaga, Kalai (2022). Using Large Language Models to Simulate Multiple Humans and Replicate Human Subject Studies. | arXiv:2208.10264 |
| `macmillanscott2024` | Macmillan-Scott, Musolesi (2024). (Ir)rationality and cognitive biases in large language models. Royal Society Open Science 11(6). | doi:10.1098/rsos.240255 |
| `goli2024` | Goli, Singh (2024). Frontiers: Can Large Language Models Capture Human Preferences? Marketing Science 43(4), 709–722. | doi:10.1287/mksc.2023.0306 |
| `song2025` | Song, Liu, Jian, Wu, Dixit (2025). Can Large Language Models Capture Human Risk Preferences? A Cross-Cultural Study. | arXiv:2506.23107 |
| `cherep2025` | Cherep, Ma, Xu, Shaked, Maes, Singh (2025). A Framework for Studying AI Agent Behavior: Evidence from Consumer Choice Experiments. | arXiv:2509.25609 |
| `mooney2025` | Mooney, Woldense, Jia, Hayati, Nguyen, Raheja, Kang (2025). Are LLM Agents Behaviorally Coherent? A Latent Profiling Approach for Social Simulation. | arXiv:2509.03736 |
| `ashok2025` | Ashok, May (2025). Language Models Can Predict Their Own Behavior. | arXiv:2502.13329 |
| `imran2025` | Imran, Kendiukhov, Broerman, Thomas, Campanella, Lamb, Atkinson (2025). Are LLM Belief Updates Consistent with Bayes' Theorem? | arXiv:2507.17951 |
| `lin2025` | Lin, Tao, Yuan, Yao (2025). Existing LLMs Are Not Self-Consistent For Simple Tasks. | arXiv:2506.18781 |
| `wang2024` | Wang, Szarvas, Balazs, Danchenko, Ernst (2024). Calibrating Verbalized Probabilities for Large Language Models. | arXiv:2410.06707 |
| `karger2024` | Karger, Bastani, Yueh-Han, Jacobs, Halawi, Zhang, Tetlock (2024). ForecastBench: A Dynamic Benchmark of AI Forecasting Capabilities. | arXiv:2409.19839 |
| `li2025` | Li, Xiong, Wu, Hooi (2025). ConfTuner: Training Large Language Models to Express Their Confidence Verbally. | arXiv:2508.18847 |
| `lu2025` | Lu (2025). Evaluating LLMs on Real-World Forecasting Against Expert Forecasters. | arXiv:2507.04562 |
| `rozado2025` | Rozado (2025). Gender and Positional Biases in LLM-Based Hiring Decisions: Evidence from Comparative CV/Résumé Evaluations. | arXiv:2505.17049 |
| `liu2025` | Liu, Chen, Zhong (2025). Large Language Newsvendor: Decision Biases and Cognitive Mechanisms. | arXiv:2512.12552 |
| `ballon2025` | Ballon, Algaba, Ginis (2025). The relationship between reasoning and performance in large language models: o3 (mini) thinks harder, not longer. | arXiv:2502.15631; doi:10.1038/s41598-026-50923-2 |
| `balasubramanian2025` | Balasubramanian, Basu, Feizi (2025). A Closer Look at Bias and Chain-of-Thought Faithfulness of Large (Vision) Language Models. | arXiv:2505.23945 |
| `choi2007` | Choi, Fisman, Gale, Kariv (2007). Consistency and Heterogeneity of Individual Behavior under Uncertainty. American Economic Review 97(5), 1921–1938. | doi:10.1257/aer.97.5.1921 |
| `apesteguia2015` | Apesteguia, Ballester (2015). A Measure of Rationality and Welfare. Journal of Political Economy 123(6), 1278–1310. | doi:10.1086/683838 |
| `reybiel2009` | Rey-Biel (2009). Equilibrium play and best response to (stated) beliefs in normal form games. Games and Economic Behavior 65(2), 572–585. | doi:10.1016/j.geb.2008.03.003 |
| `vanderklaauw2012` | van der Klaauw (2012). On the Use of Expectations Data in Estimating Structural Dynamic Choice Models. Journal of Labor Economics 30(3), 521–554. | doi:10.1086/664929 |
| `rehbeck2023` | Rehbeck (2023). Revealed Bayesian expected utility with limited data. Journal of Economic Behavior & Organization 207, 81–95. | doi:10.1016/j.jebo.2023.01.002 |
| `delavande2023` | Delavande (2023). Expectations in development economics. In Handbook of Economic Expectations, pp. 261–291. | doi:10.1016/b978-0-12-822927-9.00016-1 |
| `cherchye2025` | Cherchye, Demuynck, De Rock, Lanier (2025). Are Consumers (Approximately) Rational? Shifting the Burden of Proof. Review of Economics and Statistics 107(6), 1652–1666. | doi:10.1162/rest_a_01360 |
| `nosek2018` | Nosek, Ebersole, DeHaven, Mellor (2018). The preregistration revolution. PNAS 115(11), 2600–2606. | doi:10.1073/pnas.1708274114 |

Not included because no record was found: Kim, Kovach, Lee, Shin and Tzavellas, "Learning to be Homo Economicus".

### 9.3 Positioning notes for §2 and §9

Four of the core papers report results that a reader will set against this study. Each uses a different
construct, materials and models, and a non-detection here contradicts nothing. State the comparison in one
sentence each and do not argue that either result is wrong.

- `andrews2026` proposes label-free evaluation from axiom compliance, including subjective expected utility. This
  study measures a graded sensitivity against each arm's own stated probabilities instead of testing whether any
  rationalizing objective exists.
- `pal2025` reports that stronger models are sometimes less consistent with their own confidences. Here flagship
  arms were more sensitive than small arms within each vendor (C2).
- `tak2026` reports that "thinking" improves rationality. Here the reasoning-capable arms' standing depended on
  the domain (C4), and the arms are configured treatments.
- `bini2026` reports that prompting for rational decisions reduces biases. Here no instruction contrast was
  detected (C5), which leaves the effect unresolved, under an answer-first format with short output caps.

## 10. Exploratory position-stable resampling: what to report

Specification: `applications/seu_sensitivity_study/EXPLORATORY_POSITION_STABLE_RESAMPLING_20261114.md`, written
before the fits. Results: `resampling_report.json` in the local, uncommitted results folder
`applications/seu_sensitivity_study/results/position_stable_resampling_20261114_v1/`. All 42 fits passed the
sampler gates, with no divergences. The numbers below are for orientation; quote them from `av.resampling.*`
(for example `av.resampling.venture.changed_draws_min`,
`av.resampling.venture.rq1_openai_flagship_minus_small.draws_same_label`, `av.resampling.fits_passed`) and from
`@tbl-resampling-venture`, `@tbl-resampling-hiring` and `@tbl-resampling-subsets`.

The full chains of these 42 fits were deleted on 2026-11-16 with the author's approval, after the hash-verified
parameter projections that the report reads were confirmed intact. The specification, written earlier, says the
chains would be kept; Appendix A states the change.

This analysis is exploratory, was added after every other result was known, adds no decision, and changes
nothing in the results report. The 20 balanced draws per domain share most of their menus, so counts over draws
describe dependence on the balancing draw. They are not replications and must not be read as frequencies of
support.

Planned summaries (from the specification):

| Quantity | Venture | Hiring |
|:--|:--|:--|
| Estimands (of 10) whose sign or label differs from the primary fit: seed 42 | 6 | 7 |
| The same, all eligible menus (49 venture, 61 hiring) | 6 | 7 |
| The same, 20 balanced draws: minimum / median / maximum | 5 / 6 / 8 | 7 / 7 / 7 |
| Anthropic flagship − small: draws with the primary label | 0 of 20 | 0 of 20 |
| OpenAI flagship − small: draws with the primary label | 13 of 20 (7 not detected) | 0 of 20 (17 detected negative, 3 not detected) |
| Size slope: draws with the primary label | 1 of 20 | 0 of 20 (8 detected negative) |
| Instruction contrasts: draws with the primary label (not detected) | 20 of 20, both | 20 of 20, both |
| Menus on which all 36 observations chose the same item, all eligible | 42 of 49 | 59 of 61 |

What these support:

- The non-confirmation of sign stability does not depend on the seed-42 balancing draw. Every subset changes at
  least half of the estimands in venture and seven of ten in hiring.
- Individual labels inside the position-stable subsets are not stable. In particular the venture OpenAI
  flagship-minus-small contrast, the one within-vendor detection that survived in the seed-42 subset, is detected
  in 13 of 20 draws and not detected in 7, with medians from about −0.15 to +1.30 on the log scale.
- Neither point shows that the primary estimates are biased, and neither restores them on this subset.

An addition made after seeing these results, outside the specification, using no new fit: the draws split by
whether they contain one menu. In venture the OpenAI contrast is detected in exactly the draws that include menu
`VEN0038`, the only stable menu on which GPT-4o-mini alone chose a different item from the other arms. In hiring
the reversed OpenAI contrast and the negative size slope appear in exactly the draws that include `HIR0099`, one
of only two stable hiring menus that are not unanimous. If this is reported, label it as a post hoc observation.
It is not in the generated values, so it can be stated only in words, without numbers, unless the author asks for
it to be added to the evidence.
It illustrates the point already made in the report: within the position-stable menus the arms' choices barely
differ, so the estimates rest on a handful of menus.

Consequences for the claims in section 4:

- C2: replace "only the venture OpenAI contrast keeps its detection in the position-stable subset" with a
  statement that it does so in the preregistered subset and in the all-eligible fit, but (exploratory) in 13 of
  20 alternative balancing draws.
- C8: add one sentence that the count of changed estimands is similar under every alternative draw (exploratory).
- No other claim, and nothing in the abstract's first six points, changes.

## 11. Amendment of 2026-12-04: exploratory item effects

Approved by the author on 2026-12-04 after a written proposal. The analysis is exploratory and post hoc, was
specified after every other result was known, adds no decision, and every label under a new model is an
annotation. Nothing in sections 1–10 about the preregistered results changes.

**Sources.** Added below the preregistration in section 2, for the item-effects material only:
`reports/applications/seu_sensitivity_study/03_item_effects.qmd` (with its errata), and the dated records
`applications/seu_sensitivity_study/EXPLORATORY_ITEM_EFFECTS_20261202.md` (specification),
`…_PHASE2A_20261202.md`, `…_PHASE2_RESULTS_20261203.md`, `…_ADDENDUM_PRIOR_H_20261203.md`,
`…_PRIOR_H_VALIDATION_20261203.md` and `…_PHASE3_RESULTS_20261204.md`. Where the report differs from the
specification or the preregistration, those control.

**Numbers.** Section 3 is extended with a third generated file, `iv.*`
(`reports/applications/seu_sensitivity_study/data/item_effects_values.yml`), loaded through `metadata-files` in
`paper.qmd` and written only by `python -m analysis.item_effects_evidence --write`. `iv` values may be quoted only
in §8.4 (from its heading on), the item-effects appendix and Appendix A. The article test now resolves `iv` keys,
rejects boolean values, and enforces that placement. The report's tables and the slot figure are reused by path
from `reports/applications/seu_sensitivity_study/_item_effects/` and `figures/`. No article exporter, generated
article file or allowlisted constant changed.

**Placement and budgets.** New §8.4 "Exploratory: Arm-Specific Item Effects" (850 words, `@fig-ie-slots`); new
appendix after D, "Exploratory Item Effects" (300 words plus eight reused tables); one abstract sentence (about
175 characters); short additions to §1 (+70), §5 (+35), §7.2, §7.4 and §7.5 (pointers without numbers, +60),
§8.3 (+25), §9 (+100 and Table 6 qualifiers plus one exploratory row), §10 (+80 within existing items) and
Appendix A (+200). The §8 budget becomes about 2,400 words; the main-text target is unchanged.

**Claims added** (format of section 4):

| # | Claim | Status | Main `iv` keys | Must be stated with |
|:--|:--|:--|:--|:--|
| C11 | Arm-level item effects predict held-out presentations better than the primary model in every group, and reduce but do not account for the excess repetition | Exploratory; held-out rule fixed in the specification | `p3.held.*.diff`, `.se`, `p3.same_item.*`, `p3.cia.*` | Adds no decision; in-sample checks optimistic; cross-instruction agreement remains far above prediction; item and symmetric position preferences not separable; grouped LOO unreliable |
| C12 | Under M1, 4 of 26 slot labels change (annotations): venture Sonnet 4.5 − GPT-4o, both size slopes, matched o3-mini; all others keep their labels | Annotations | `p3.changed.M1`, `p3.n_slots`, `p3.slots.*`, `p3.interpreted.*` | Different estimand; only slots whose arms separated in simulation are interpreted; GPT-4o attenuated by the frozen priors; unchanged labels are not robustness evidence where not interpreted; width ratios are not undercoverage |
| C13 | The size slope depends on how menu- and arm-level heterogeneity are modelled | Annotations | `p3.slots.*.size_slope.M1.est`, `p3.m3.*`, `p2.m2.slope_*` | Median inside ROPE under M1 although intervals exclude zero; M3 arm slopes of both signs; M3 − M1 LOO unreliable; M2 not estimable; M1 under-disperses in the menu-clustered simulation |
| C14 | In hiring, Haiku 4.5 is the only interpreted arm whose alignment share differs from GPT-4o's with an interval excluding zero | Exploratory, descriptive, no decision rule | `p3.r2diff.hiring.*`, `p3.arm.*.claude_haiku_4_5.r2` | Not wrong or insincere assessments; may include position preferences; not a ranking; no interpreted venture difference; GPT-4o-mini similar but not interpreted |
| C15 | In simulation, the item-effect model invents no item effects, and small item effects make the primary model's intervals too narrow for its own estimates | Exploratory simulation | `p2.t0.*`, `p2.same_item.*`, `p2.t1.m0_dispersion_*_max` | Ten datasets per scenario; conditional on a simulated truth; not a measured undercoverage of the real primary intervals |

**Wording decisions taken by the author.**

- Arms or blocks that did not separate in simulation: "not interpreted: at this design, their sensitivity and
  item-effect scale did not separate in simulation" (combining specification section 8 and the report).
- Label changes under M3 are described by model ("not detected under M1 and M3"), without the
  "slope-heterogeneity-sensitive" tag, because the report compares M3 with M0 while specification section 4.5
  frames M3 as a change from M1. The reused slot tables keep the report's annotation column, and the appendix
  says so.
- The availability statement (section 8.2) adds the item-effects report and its dated records.
- Wording in the report or the dated records that this brief forbids is not carried over: "null instruction
  effects" becomes "not detected"; "far better" becomes "better under the pre-declared rule"; the report's "most
  fragile result" is not used; no Haiku 4.5 − Sonnet comparison is made, because none is generated.

**Text changed.** §9 no longer calls item effects and arm-specific slopes untested proposals; it reports that
they were fitted, that menu-level sensitivity could not be estimated, and that a discrete mixture and position
terms remain proposals. Table 6 rows C2–C7 and C9 gain exploratory qualifiers, and one exploratory row is added.
§7.5 has a fifth qualification. Appendix A's opening sentence now refers to the preregistered analysis.

## 12. Amendment of 2026-12-12: introduction revisions after the author's comments

Made at the author's request in response to his comments on §1 (`local/my_comments_on_seu_study_paper.md`). No
result, decision or generated file changed.

- **Motivation.** "Language models are increasingly asked to choose under uncertainty" had no support, and its
  examples were the study's own domains. It now states only what three cited papers report, each checked against
  its abstract on 2026-12-12: decision support under uncertainty (`liu2024`), choices between job candidates
  (`rozado2025`) and shopping agents in a simulated store (`cherep2025`).
- **Consistency tradition.** One sentence cites Ramsey's view of the laws of probability as laws of consistency
  for partial belief. New key `ramsey1931`.
- **The question.** "Follow from" became "are consistent with", here and in the abstract, with a sentence that
  the relation is SEU consistency under analyst-fixed utilities and "as if", not causal. The paragraph was
  reordered so that "the question is one of internal consistency" follows the question directly.
- **Terminology.** "Systematic utility" was replaced by a description as a conditional logit with one
  explanatory variable; "the request" is now "each request to a model's API", with a pointer to Table 1.
- **Picking and choosing.** §3.2 states that SEU leaves the selection among tied maxima free
  (`ullmannmargalit1977`) and that the model treats such selections as uninformative. §1 and §8.2 note that the
  position-stable rule nonetheless treats such picks as instability, and §1 says the stability examined is that
  of the estimates, not of the choices. New key `ullmannmargalit1977`.
- **Approved list (section 9).** `ramsey1931` and `ullmannmargalit1977` are added at the author's suggestion.
  `liu2024`, `rozado2025` and `cherep2025` move from optional to used.
- The working title (section 8.1) still reads "Act on Their Own Stated Probabilities"; it is left for the author.

## 13. Amendment of 2026-12-13: menu size and instruction comparisons

Made at the author's request after his further comments on §1 and §2. No result, decision or generated file
changed, and no citation was added.

- **Menu size.** §7.5 gains a paragraph, "A counterintuitive direction", after the decision sentence. It notes
  that a cognitive-load intuition suggests a negative sign, which the preregistration left open. It then gives
  two design features that bear on the reading: the slope is measured against a softmax that already predicts a
  falling maximizer share, and larger menus add authored weak fillers that a softmax can set aside only through a
  larger α. It ends by noting that arm-specific slopes differ in sign. §1 flags the direction in one phrase.
- **Instruction comparisons.** §9's sentences on `bini2026` and `tak2026` are expanded:
  - the constructs differ (bias tasks against own-assessment tracking);
  - the posterior places little probability on large arm-averaged instruction effects;
  - under the answer-first format, the deliberative instruction is not a "thinking" manipulation for the
    non-reasoning arms, so the closer comparison is with the reasoning-capable arms and the descriptive Sonnet
    pair.

  Both abstracts were reread on 2026-12-13. §2 gains a pointer to §9. This extends section 9.3's
  one-sentence-each guidance for these two papers, at the author's request.

## 14. Amendment of 2026-12-14: domain screen

At the author's request, §4.2 motivates the screen with a held-out job candidate and explains the order of
transformation and averaging, the ridge regressions and the domain score. It contrasts the screen with the
latent belief map in §3.4: the screen predicts stated assessments from profiles before choice collection and
selects domains. Neither predictions nor across-arm averages replace an arm's stated probabilities in the
anchored choice model. No threshold, result, decision or generated file changed.

## 15. Amendment of 2026-12-15: independent accuracy audit

This amendment records corrections to the article and ledger, not changes to the protocol or analyses.
The audit starts from `d20268f`, including the preceding domain-screen revision. It uses the preregistration
and dated records for prespecification, frozen inputs and code for implementation, saved draws and choices
for results, and primary publications for external characterizations. The inherited reports are evidence,
not authority for stronger interpretations. No frozen decision, source record, generated number or report
was changed. Earlier amendments above remain as history; this section governs where they differ.

- **Construct and mathematical scope (§§1, 3, 5, 9–10).** Use "as if" and distinguish stated probabilities,
  imposed utility spacing, fitted response per unit of an assessed gap, and observed maximizer shares.
  Selection among tied maxima is unrestricted by SEU. Within a tied set identity conditional on the set is
  uninformative for sensitivity, but choosing the set can be informative. Condition the softmax
  augmentation result on an unchanged menu, fixed sensitivity and added strictly submaximal alternatives.
  The cited methodology v1 proposition identifies a scalar conditional on fixed values. The actual
  feature Jacobian supplies the local scale counterexample to the original study model, not to all latent
  maps. Keep realized-scale and slope identification distinct from prior regularization of the additive
  decomposition, and from precision. The decision rule uses equal-tailed intervals and the median; do not
  imply equivalence, a validated magnitude cutoff or joint error control.
- **Screen, prompts and conduct (§§4–6 and app. A/B/G).** The screen holds out an assessment target with
  fixed full-domain feature preprocessing; it uses leading standardized PCs, clipped log ratios to the best
  outcome and across-arm means. The label axis and construction-gap checks are separate from the
  assessment screen and the choice likelihood. Distinguish neutral assessments saved before production
  choices, nominal assessment budgets and actual reasoning headroom, requested endpoints and identifiers
  returned with the production choices. The first-line format is not a claim about internal processing.
  Model roles are not isolated treatments. Record the original replacement evidence, post-collection
  sampler settings and finite scope of the computational checks. The archived results report's statement
  that *all* position-stable settings preceded collection is too broad: the scientific specification was
  fixed, but settings reused the accepted venture retry. Label the exploratory sequence as resampling after
  the preregistered results, then item effects after resampling.
- **Numerical interpretation (§§7–9 and app. C/D/F).** State the decision family as named and distinct, with
  no multiplicity adjustment. Preserve all primary labels and distinguish sensitivity annotations. Read
  instruction intervals on the chosen scale, not as evidence of equivalence or as a test of a difference
  between presentation orders. Matched comparisons reuse both domains' observations. Assessment-SD
  results change units without refitting. Conditional ceiling slices can inform the lower range even
  without an upper bound; eventual decay alone does not ensure precision. The common size slope comes from
  the full likelihood, not an average of fitted arm slopes or a trend in raw maximizer frequency. Changes
  in the outcome-selected subset are signs or labels of named estimands; size balancing is not required for
  estimability in the actual all-eligible sets. The single-menu associations are post hoc, not deletion
  effects. In-sample predictive flag counts are not calibrated by their nominal interval mass and
  aggregate discrepancies do not locate the departures or identify their cause.
- **Exploratory item effects (§8.4 and app. A/E).** Joint held-out scores combine both prediction directions
  on the same menus, not new-menu forecasts. The score uses available instruction choices and a task-menu
  clustered SE. Within-menu position aliasing is not general nonidentification of arm-wide position and
  item terms across varied layouts. The simulation classification applies only to its declared truths
  and gate-valid fits. Dispersion ratios are not real-data coverage; the simulated attenuation does not
  establish real-data bias. M3's arm-slope validation was on the venture design, and M2's observed-data fits
  failed. Conditional ceiling classifications are from selected M1 draws and use the analytic criterion
  rather than the specified slices, with upper quantiles checked against M0 primary only. Neither M3's
  M0-referenced labels in the protected tables nor the matched slope's displayed rule label is a new
  decision. Reuse the protected tables and clarify their scope in surrounding prose. Do not interpret
  aggregated item-effects predictive flag counts that mix probability-based scores not recomputed on
  working values with valid choice-based checks.
- **Records, citations and render.** Use the approved works only; compare different constructs and
  interventions narrowly rather than claiming replication or contradiction. Andrews's rationalizability
  penalties are also graded. Compare Bini's role framing, not the mere mention of expected utility.
  Correct the Harless and Wilcox bibliography details and preserve von Neumann's surname in the
  article-local citation of the same approved work. Distinguish rendering from
  access to the saved posterior inputs; the release is planned, not complete. The original simulated
  choice inputs are missing. Historical recovery counts recompute, but exact artifact matching under
  the current checkout fails on a later config hash and last-bit numerical differences and associated
  derived hashes. Keep the two author placeholders and the working title pending a decision. Appendix
  lettering after the item-effects insertion is E for item effects, F for model/estimation and G for the
  amendment map. Figures and generated tables retain their sources; correct caption or table collisions
  using article-side formatting only.

## 16. Amendment of 2026-12-15: second independent accuracy review

This amendment records corrections to the article and ledger after a second independent review of `25b4255`,
not changes to the protocol or analyses. Like section 15, it uses the preregistration and dated records for
prespecification, frozen inputs and code for implementation, the saved phase reports and generated values for
results, and primary publications for external characterizations. No frozen decision, source record, generated
number, figure or report was changed, and no fit or provider call was made. Earlier sections remain as history;
this section governs where they differ, including the C6 wording in section 4 and the availability wording in
section 8.2.

- **Abstract and introduction.** State the matched result as detections for three of six arms, not as a
  property of the other three. Describe the item-effects repetition result by direction: M1 matches same-item
  repetition in sample, but held out it lies inside the band in one direction per group and over-predicts
  repetition in the other; the remaining under-prediction is agreement across instructions. When reporting
  that the arm-average slopes meet the rule with arm-specific slopes, also report that the individual arm
  slopes differ in sign.
- **Design (§4).** The originally planned latent map read the same profile-text embeddings that the screen was
  specified to check (`item_validation.py` R3; `data_preparation.py`); the methodology paper's map reads
  assessment text. The screen predicted probabilities already stated and used no choices; the anchored model
  does not use embeddings, but the frozen screen's domains were kept. The choice prompt introduced the
  assessments without saying who wrote them; only the SEU instruction says "your assessed likelihoods", so the
  SEU-neutral contrast also changes that attribution. "Flagship" and "small" are reporting roles within each
  vendor's arms, not claims about a vendor's newest or largest model.
- **Results and discussion (§§7, 9, 10).** Include GPT-4o, slightly lower at size eight, in the venture
  endpoint comparison. Frame the instruction-design paragraph as bearing on how the comparisons can be read
  (a detection would also have been ambiguous). Report the position-stable changes to the domain-dependent
  comparisons (five of six labels change, venture Sonnet 4.5 thinking reverses, all six medians are positive,
  hiring o3-mini keeps its label) in §8.2, §7.2 and Table 9, and the hiring Sonnet 4.5 presentation-1 change in
  Table 9. State C6 as higher sensitivity in matched hiring than in matched procurement. The arm comparisons
  compare decision quality only in the internal-consistency sense of §3.5. In §10, the construct is conformity
  to SEU; the named estimands compare the sensitivity that indexes it.
- **Exploratory item effects (§§7.2, 7.5, 8.4, Table 9, §10, app. A/E).** The specification fixed recovery
  criteria only for arm and task contrasts. Applying the coverage threshold to M1's instruction contrasts and
  size slopes, and treating unclassified o3-mini as not interpretable, were first stated with the real-data
  results; say so rather than "met the recovery criteria". Report the common-target slope simulations that the
  specification names as evidence on M0's intervals: under menu clustering and arm-specific slopes the primary
  model's common slope under-covered, and common-slope estimates in M0 and M1 were biased toward zero, so the
  primary slope intervals may be too narrow if menus cluster or slopes differ by arm. M1's under-coverage under
  arm-specific slopes has no generated key and is stated without a number. Report that M0, fitted to data
  generated at its own fitted venture values, shrank contrasts against GPT-4o toward zero, and that M1's
  venture contrasts against GPT-4o inherited the attenuation: these qualify magnitudes, not signs, and do not
  estimate real-data bias. Count the invention checks as classifications per extension and block; give dispersion
  medians with the maxima; state that the matched separability criterion required every valid fit and that the
  classification may be conservative for GPT-4o-mini and Haiku 4.5. Figure 7's marker fill shows
  interpretation status, not detection, and its labels are in the slot tables. Appendix E notes the three
  boundary cases that three-decimal rounding hides in the discrepancy table; Appendix A states that no fit was
  left half-run, retried or replaced.
- **Citations.** Bini et al.: a one-sentence expected-utility role prompt raised the share of rational
  responses modestly (pooled over models), while a detailed expected-utility procedure did not reduce biases.
  Pal et al.'s first design checks bets against each model's own elicited confidence under a given utility;
  the distinction from this study is a graded response to expected-utility gaps under fixed analyst utilities.
- **Availability and Appendix D.** The scripts that ran the fit campaigns and assembled the dated fit and phase
  reports are in the git-ignored `local/` directory, so the availability statement lists what the repository
  contains and says that those scripts are not currently in it. Appendix D explains why the untested, flipped
  and stable menu counts sum to more than 140.
- **Pending author decisions.** The working title: its "act on" and unqualified "language models" read more
  causally and more generally than the evidence, and the arms were not told that the displayed assessments were
  their own except through the SEU instruction. Candidates added to those in section 8.1: "How Closely Do
  Language-Model Choices Track Their Own Stated Probabilities? A Preregistered Study of Expected-Utility
  Sensitivity in Six Model Configurations" and "Choosing As If Maximizing Expected Utility Under Self-Stated
  Probabilities: A Preregistered Study of Six Language-Model Configurations". Also pending: whether to cite
  Yamin et al. (2026; arXiv:2602.06286 and arXiv:2605.08556) in §2, since no reference is added without
  approval; and whether to release the `local/` scripts or keep the narrowed availability statement. The two
  author placeholders remain.

## 17. Amendment of 2026-12-15: author decisions after the second review

This amendment records the author's decisions on the items left pending in section 16. It changes no protocol,
analysis, decision or generated value.

- **Title.** Adopted: "How Closely Do Language-Model Choices Track Their Own Stated Probabilities? A Preregistered
  Study of Expected-Utility Sensitivity in Six Model Configurations". It replaces the working title of
  section 8.1; earlier candidates remain as history.
- **References.** Approved and added to `paper/references_extra.bib`: Yamin et al. (2026), arXiv:2602.06286
  (`yamin2026beliefs`), and Yamin et al. (2026), arXiv:2605.08556 (`yamin2026preferences`), checked against
  their full texts (v3 and v2). §2 describes both studies as pairing elicited probabilities with separately
  elicited decisions in clinical diagnosis tasks: the first tests consistency with a near-rational decision
  maker without assuming a utility function, and the second fits a logit model to recover costs. §9.2 adds that
  discrepancies were small for the strongest models in the first, and that the second fixes the logit scale and
  estimates costs, the converse of this study's fixed utilities and estimated sensitivity. Do not describe either
  as estimating a graded response to expected-utility gaps under fixed analyst utilities.
- **Scripts in `local/`.** Delegated to the reviewer, who chose to release the dated scripts that ran the fit
  campaigns and assembled the fit and phase reports with the planned data release, byte-identical so that the
  hashes recorded in the dated notes still verify, without the notes, review prompts and archives that share
  the directory. Until then the article says that their release is planned and that they are not yet in the
  repository (back matter and §1); section 8.2's availability wording is superseded. A read-only check on
  2026-12-15 found no credential-like literals in the top-level scripts. Four contain absolute home-directory
  paths, and most import other dated scripts, so the release should include the whole dated set.

## 18. Amendment of 2026-12-15: accuracy reconciliation

These corrections supersede earlier wording, not the analyses, generated values or decisions.

- **A1 (§§7.5, 8.4, 9 Table 9, 10 and Appendix E).** The later interpretation rule uses T1 coverage.
  T2 assesses a generating common slope under menu clustering. In T3 the Phase 2 reporter instead averages
  the generating arm slopes equally. Missing that mean does not establish miscalibration for a common slope.
  The saved venture results show negative M0 and M1 median errors against each scenario's target.
- **A2–A3 (§7.2).** The stable subset loses the opposite signs across domains, not necessarily domain
  differences. Simulated attenuation does not establish sign stability: some T0 o3-mini medians cross zero.
- **A4 (Appendix E).** The reported flag counts exclude the inapplicable A4 probability scores
  (`analysis/study_results_evidence.py`, `flag_counts`). The ceiling routine checks for nonmaximizers.
  Unequal menus were verified separately in the assessed cells, not required by a code guard.

## 19. Amendment of 2026-12-26: uncertainty, commitment and performance

- At the author's request the abstract states the benchmark in its opening question without the final
  disclaimer about accuracy and outcomes. The distinction remains in the article.
- §1 distinguishes certainty, risk and uncertainty as used here. SEU uses personal probabilities in the
  same calculation as under risk; the study need not assume precise probabilities are always appropriate.
- §3.4 explains the methodology paper's use of Levi's distinction. The as-if interpretation assumes
  commitment to SEU maximization and allows failures of performance. Neither an actual commitment by an
  arm nor Levi's endorsement of SEU follows. Identification now starts a separate paragraph.
- No reference, empirical result or decision changed.

## 20. Amendment of 2026-12-26: abstract scope and introductory qualifications

- At the author's request the abstract ends with the unadjusted family counts. The matched comparison,
  size slopes, position-stable check, repetition and exploratory item effects remain in §1 and the body.
- §1 explains the candidate–vendor pairing before reporting the comparison. “Under the primary model”
  suffices to qualify the provisional size result. The limits of the benchmark accompany the question.
- Distinguish the menu restriction (§8.2), predictive discrepancy (§8.3) and exploratory models (§8.4).
  Use the sign-only counts for named posterior medians, not counts including label-only changes.
  Explain that exploratory comparisons do not change preregistered decisions rather than calling them
  “annotations” without explanation. No result or decision changed.

## 21. Amendment of 2026-12-27: interpreting sensitivity and identification

- §3.2 explains ties with a hypothetical menu. SEU permits any maximizer; the equal split is a softmax
  implication. §3.3 recalls the introduction's distinction between sensitivity and decoding temperature.
- §3.4 identifies Amendment 1 as a preregistration amendment and links the amendment map. It separates
  the planned belief map's likelihood ambiguity from prior preferences, identification from precision
  in ceiling cells, and the realized cell level from its decomposition under the hierarchical priors.
  No analysis, estimate, decision or citation changed.

## 22. Amendment of 2026-12-29: the argument in §3.4

Keep the commitment/performance interpretation separate from the decision to anchor. Motivate conditional
identification with a pair of alternatives, then ask whether the planned map can distinguish gaps from
sensitivity across menus. Explain why it cannot on these materials before introducing Amendment 1 as the
response. Close with what the anchored design identifies and why precision is a separate matter. Footnotes
retain the local rank argument and the distinction between cell levels and their decomposition.

## 23. Amendment of 2026-12-30: top-down structural review

The author asked for a review of the whole article from the top down: article, sections, paragraphs, then sentences.
The section order was kept. The problem was inside the sections, where names, rules, qualifications and project
chronology often came before the question they answered. No decision, citation, equation, figure or generated value was
changed, and no evidential status. New explanatory statements and their sources are ledger rows N1–N22. §3.4 and the back
matter were left alone. The revision was then read by a first-time reader and audited twice against the baseline and the
primary sources; the findings were checked and corrected.

**Placement. These points supersede earlier instructions where they differ.**

- *Introduction.* Order: motivation; consistency; certainty, risk and uncertainty; the question; the maximizer share and
  sensitivity as two summaries of conformity; the design; what the 26 comparisons are between and what a detection is;
  findings; the two results that limit them; the post hoc extension; contributions. It now says that the menus displayed
  the arm's assessments, and that only one of the four flagship-minus-small detections keeps its label in the
  position-stable subset (claims C2 and C8 together). The roadmap paragraph is gone.
- *§3.2.* Why a graded measure is needed, the softmax, the meaning of α, its use of the whole menu, ties, then realized
  cell sensitivity. The intercept remark is a footnote.
- *§3.3.* Explains the unit of sensitivity and the Amendment 6 transformation, formerly in §7.4. §§7.2 and 7.4 report
  what changes on that scale.
- *§4.* The procedure is described in the order an arm meets it. §4.4 opens its paragraph on presentations with the
  studies of order and position sensitivity formerly cited in §8.3. §4.5 says why a matched comparison is needed. The
  domain screen moves from §4.2 to the end (`sec-screen`), rationale first, with its method in two footnotes.
- *§5.* The dated timeline is replaced by an opening paragraph; the dates are in @tbl-amendments. The six questions are
  stated in words, with the one expected direction. The planned checks come before the labels attached to them, each with
  its reason.
- *§7.4.* Meaning of a task contrast, results, Haiku 4.5, GPT-4o and its ceiling cells, GPT-4o-mini. *§7.5.* What the
  slope asks, then results, six qualifications (the fifth of section 11 is split in two), status and direction.
- *§8.2.* The domain-dependent changes are summarized; @tbl-stable-summary has each one.
- *§8.4.* Question, status and results in brief; model; alignment share; variants; what can be interpreted, with the
  separability criteria stated; the simulations of the primary model; prediction and repetition; named comparisons;
  menu size; alignment. Dispersion ratios and some coverage counts are in footnotes.
- *§9.1.* Answers the article's question, then gives the two limiting results and the claims table.
- *§10.* A "Display order" item collects the position-stable result, and "Treatments" notes that every choice request
  displayed the arm's probabilities.
- *Appendices.* Tables that no text introduced are now introduced where they appear.

**Wording.**

- "Full-menu, one-at-a-time checks" and "position-stable" are defined in §5.3 and used unchanged after that; §1 glosses
  the first.
- The companies are *providers*; *vendor* is kept for the procurement alternatives. @tbl-arms, which is generated, still
  says "Vendor and role", and §4.2 says so.
- "Conformity" is the construct; "maximizer share" and "sensitivity" are its two summaries. Claim C1 now reads
  "maximizer shares are high".
- "Named comparisons" replaces "slots" in prose. Generated tables still say "slots", "pool", "prompt" and
  "Matched RQ5"; a footnote in §3.3 explains "pool" and "prompt".
- The abstract keeps the scope and ending of section 20. It defines sensitivity in a clause, says what the seven checks
  vary, and says that the undetected comparisons are unresolved.
- Kept because earlier amendments fixed them: both simulation targets in §§7.5 and 10; the item-effects repetition result
  by direction in §1; the limits of the SEU instruction in §7.3; the comparison of the screen's regression with a latent
  belief map; the note that the position-stable restriction selects on the observed choices.

**One addition to the results.** §7.2 now says, in words, that the hiring-minus-venture difference for
Sonnet 4.5 − Haiku 4.5 includes zero per standard deviation of assessed expected utility. Amendment 6 requires such
changes to be flagged, and the saved report flags this one, but the results report's table omits RQ4 and has no generated
key for it (ledger R12a).

**Length.** Main prose grew, because several steps had been taken without a reason. The budgets in section 5 (as amended
in sections 11–13) are exceeded most in §§1, 3 and 8, chiefly §8.4. Counts and possible cuts are in the review report,
which is kept outside the repository.

**For the author to decide.** Whether the abstract should mention the position-stable result; moving parts of §8.4 to the
item-effects appendix; moving §4.7 to an appendix; shortening §10 to cross-referenced items; ending on something other
than the list of limitations; whether to present the anchored measure as a contribution in its own right; aligning the
vocabulary of generated tables; adding a generated key for the RQ4 unit change. The two `[[MISSING]]` placeholders (data
release, acknowledgements) remain.

## 24. Amendment of 2027-01-01: author decisions after the structural review

The author decided three of the items left open in section 23. No decision, estimate, citation, equation, figure or
generated value changed.

- **Abstract.** It now reports the preregistered position-stable check: on menus where no choice changed with display
  order, a restriction that itself selects on the choices, only one of the four flagship-minus-small detections kept its
  label. This supersedes section 20 on that point only. The matched comparison, size slopes, repetition and exploratory
  item effects still stay out of the abstract, and it still ends with the unadjusted family counts.
- **RQ4 on the other unit (ledger R12a).** Kept in §7.2 and reworded to say that all but one of the named contrasts still
  exclude zero. The author asked how it could be confirmed. It was recomputed from the saved primary draws (warmup
  excluded) and the raw assessments, without project code and over all pairs of draws: −0.168 [−0.385, 0.050], against
  −0.167 [−0.385, 0.051] in the saved complete report, which samples the pairs. Amendment 6 requires the change to be
  flagged. Open: the results report's list of scale-dependent changes omits it, and there is no generated key.
- **Cuts.** The simulations of the primary model and of its size slope move from §8.4 to the item-effects appendix. §8.4
  keeps their conclusions in words and now says where M2 is introduced that no real-data M2 fit passed the gates. The
  domain screen moves from §4 to a new Appendix H (`sec-screen`), placed last so that the other letters do not change.
  §4.1 keeps the criterion, the scores, the exclusion of insurance, and what the screen did and did not determine. This
  supersedes section 14 and the placement in section 23. The other possible cuts in the review report were not made.

## 25. Amendment of 2027-01-01: RQ4 on the assessment scale in the results report

Closes the open point in section 24, at the author's request. The exporter had extracted the Amendment 6 results for
each fit but not those for RQ4, so the results report listed three scale-dependent changes and omitted the rest. It now
extracts them (`analysis/study_results_evidence.py`, `analysis/study_results_render.py`), adds
@tbl-assessment-scale-rq4 and generated keys under `rv.a6.rq4`, and states the change for Sonnet 4.5 − Haiku 4.5 and
five further changes among pairs that are not named contrasts. The supplement gained 24 entries; no existing value,
table or figure changed. §7.2 now quotes the generated values (ledger R12a). The article does not report the five
unnamed changes, because it reports no interval for those pairs; its count of agreeing orderings, 10 of 15, is the same
on both scales. The dated write-up of 2026-11-03 is left as a record.
