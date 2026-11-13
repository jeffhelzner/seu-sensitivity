# Results Report Review 1: Author Comments and Disposition

Date: 2026-11-12

Review: [author's first-round comments](../../local/my_review_of_results_report.md) on review draft 1 of the
[results report](../../reports/applications/seu_sensitivity_study/02_results.qmd) (commit `04cc837`).

All comments were accepted and implemented in review draft 2. No estimate, decision, fit, supplement value
or figure changed: the edits are prose, cross-references and two bibliography entries. The generated-evidence
check (`python -m analysis.study_results_evidence --check`) and the report tests pass, and the report renders
without warnings or unresolved references. This disposition authorizes no fits, provider calls or pushes.

## Comment Dispositions

| Comment | Disposition |
|---|---|
| Purpose: add experimental philosophers as readers | Accepted. Philosophers, including experimental philosophers, are named as intended readers, and a short "For Philosophers" synthesis subsection covers the commitment/performance framing, the null instruction result, context dependence and relativity to imposed utilities. It makes no claims about human rationality or the correctness of SEU. |
| §1.1: what the SEU instruction means | Answered and documented. The instruction does not present the analyst's utilities. It asks for the alternative that "maximizes subjective expected return" (hiring: "expected performance value") "given your assessed likelihoods for each possible outcome and the value of those outcomes", so values are left to the arm. The ordered, evaluatively explicit consequence labels and the displayed probabilities make an ordering consistent with the analyst's plausible, but neither the ordering nor the middle value was elicited or tested. An arm maximizing under different utilities could appear less sensitive. The report now says this and links to the frozen templates in the design report. |
| §1.1: "not measures of decision quality" conflicts with the design report | Accepted as an inconsistency. The wording now follows the design report: sensitivity is a graded measure of decision quality in an internal-consistency sense, assessed without an answer key, and not an external measure (accuracy, realized outcomes, well-grounded assessments, fairness, deployment suitability). Aligned in §1.1, the summary, the AI-safety implications and the limitations. |
| §2: reference for sampler gates | Accepted. Links to the report's estimation section and to the design report's "Parsing, Exclusion, and Fit Validity". |
| §2: reference for the 26 named decisions | Accepted. Links to the report's decision-rule section and the design report's "Decisions, Uncertainty, and Multiplicity". |
| §3.2: why expected utilities lie in [0, 1] | Accepted. The report now explains that this follows from assigning utilities 0 and 1 to the worst and best consequences with probabilities summing to one, and that sensitivity values are tied to this normalization (rescaling utilities rescales alpha inversely). |
| §3.3: explain ratios of geometric means | Accepted. Added a worked example with invented values (draw-wise contrast, geometric versus arithmetic means), an explanation of why log-scale averaging was preregistered, and a note that reported ratios are exponentiated posterior quantiles of the draw-wise contrast, not ratios of cell medians. |
| §3.4: origin of the detection rule and ROPE | Answered and documented. The ROPE concept (Kruschke 2013, 2018) and sign resolution (probability of direction, Makowski et al. 2019) are established. The combination is the study's own and is more permissive than Kruschke's HDI+ROPE rule, with no equivalence outcome. History: the study plan v0.5 §8.3 proposed log 1.25 as a default to be calibrated to recovery precision. The September 6 decision memo instead adopted log 1.25 and log 1.05 per alternative as substantive choices. Amendment 3 fixed the central 90% equal-tailed interval and the median condition. All of this was frozen before collection. Two bibliography entries were added (`kruschke2018`, `makowski2019`). |
