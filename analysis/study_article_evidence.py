"""Generated evidence for the SEU sensitivity study article (no hand-typed numbers).

The article reuses the results report's portable supplement and generated values unchanged. This module adds
what only the article needs, without touching any results-report output:

* ``--refresh`` reads the local, gitignored exploratory position-stable resampling report (2026-11-14) once and
  writes the compact supplement ``working_papers/seu_sensitivity_study/paper/data/article_evidence.json``.
* ``--write`` renders the article includes (``paper/_generated/*.qmd``), the article values file
  (``paper/data/article_values.yml``, quoted as ``{{< meta av.* >}}``) and the article figures from the results
  supplement, the design evidence bundle and the article supplement alone. ``--check`` (the default) regenerates
  them in memory and requires byte-identical text and identical figure-input digests. ``--check-sources``
  additionally re-extracts from the local sources and requires an identical article supplement.

Run from the repository root:
  conda run --no-capture-output -n seu-sensitivity python -m analysis.study_article_evidence [--refresh|--write|--check]
"""

from __future__ import annotations

import argparse
import json
import math

from analysis.study_results_evidence import POOLS, RESULTS, ROOT, Sources, digest, rel, require, sampler_row, serialize
from analysis import study_results_evidence as results_evidence

RESAMPLING = RESULTS / "position_stable_resampling_20261114_v1"
PAPER = ROOT / "working_papers/seu_sensitivity_study/paper"
SUPPLEMENT = PAPER / "data/article_evidence.json"
SCHEMA = "seu_article_evidence_v1"
ALL = "all_eligible"
ROW_FIELDS = ("median", "lower_90", "upper_90", "median_sign", "decision")
SUBSET_FIELDS = ("seed", "balanced", "duplicate_of", "same_as_preregistered_subset", "menus", "observations",
                 "mean_menu_size", "unanimous_menus", "status")


def expected_decision(row, rope):
    excludes = row["lower_90"] > 0 or row["upper_90"] < 0
    if not (excludes and abs(row["median"]) > rope):
        return "not_detected"
    return "detected_positive" if row["median"] > 0 else "detected_negative"


def check_against_results(pool, estimands, results):
    """The exploratory report must describe the same primary and seed-42 estimates as the results supplement."""
    primary = {row["id"]: row for row in results["decisions"][pool]}
    stable = {row["id"]: row["estimates"]["position_stable_subset"] for row in results["stable"]["pools"][pool]["comparison"]}
    require(sorted(estimands) == sorted(primary) == sorted(stable), f"{pool}: estimand family differs from the results supplement")
    for name, value in estimands.items():
        for label, row, reference in (("primary", value["primary"], primary[name]),
                                      ("seed-42 subset", value["preregistered_subset_seed_42"], stable[name])):
            require(row["decision"] == reference["decision"] and all(
                math.isclose(row[key], reference[key], rel_tol=0, abs_tol=1e-12) for key in ("median", "lower_90", "upper_90")),
                f"{pool}/{name}: {label} differs from the results supplement")
        rope = primary[name]["rope_half_width"]
        for label, row in value["by_fit"].items():
            require(row["decision"] == expected_decision(row, rope), f"{pool}/{name}/{label}: label violates the decision rule")


def extract_resampling(sources, results):
    report = sources.json(RESAMPLING / "resampling_report.json")
    plans = sources.json(RESAMPLING / "plan.json")
    status = sources.json(RESAMPLING / "status.json")
    specification = sources.json(RESAMPLING / "specification.json")
    sources.touch(RESAMPLING / "authorization.json")
    sources.touch(RESAMPLING / "toolchain.json")
    require(status["status"] == "completed", "Resampling sequence is not complete")
    require(report["exploratory"] is True and report["preregistered"] is False and report["decision_count"] == 0,
            "Resampling report must be exploratory and add no decision")
    require(digest(ROOT / specification["path"]) == specification["sha256"] == report["specification"]["sha256"],
            "Specification differs from the version recorded before the fits")
    retention_path = RESAMPLING / "chain_retention.json"
    retention = sources.json(retention_path) if retention_path.exists() else None
    out = {
        "exploratory": True, "preregistered": False, "decision_count": 0,
        "interpretation": report["interpretation"],
        "authorization": {key: report["policy"][key] for key in ("approved_on", "proposal", "statement", "status")},
        "specification": specification,
        "full_chains_retained": retention is None,
        "chain_retention": retention and {key: retention[key] for key in ("deleted_on", "statement", "files", "bytes", "kept")},
        "pools": {},
    }
    settings = None
    for pool in POOLS:
        value = report["pools"][pool]
        subsets, samplers = {}, {}
        for label, subset in value["subsets"].items():
            subsets[label] = {key: subset.get(key) for key in SUBSET_FIELDS}
            if subset["duplicate_of"]:
                continue
            result = sources.json(RESAMPLING / pool / label / "result.json")
            manifest = sources.json(RESAMPLING / pool / label / "launch_manifest.json")
            require(result["status"] == subset["status"] and label in plans[pool], f"{pool}/{label}: inconsistent records")
            fit_settings = {key: manifest["settings"][key] for key in ("chains", "iter_warmup", "iter_sampling",
                                                                     "adapt_delta", "max_treedepth", "seed")}
            settings = settings or fit_settings
            require(fit_settings == settings, f"{pool}/{label}: sampler settings differ")
            samplers[label] = sampler_row(result["diagnostics"])
            subsets[label].update(sample_minutes=result["sample_seconds"] / 60, machine=result["toolchain_machine"],
                                  draws=result["posterior_draws"], **samplers[label])
        estimands = {name: {"primary": {key: row["primary"][key] for key in ROW_FIELDS},
                            "preregistered_subset_seed_42": {key: row["preregistered_subset_seed_42"][key] for key in ROW_FIELDS},
                            "all_eligible": row["all_eligible"], "balanced_draws": row["balanced_draws"],
                            "by_fit": row["by_fit"]}
                     for name, row in value["estimands"].items()}
        check_against_results(pool, estimands, results)
        eligible = plans[pool][ALL]["retention"]
        out["pools"][pool] = {
            "sampler_valid_fits": value["sampler_valid_fits"], "sampler_invalid": value["sampler_invalid"],
            "eligible": {"menus_total": eligible["menus_total"], "menus_stable_everywhere": eligible["menus_stable_everywhere"],
                         "by_size": eligible["retention_before_balance"]},
            "subsets": subsets, "estimands": estimands,
            "estimands_changed_from_primary": value["estimands_changed_from_primary"],
        }
    out["settings"] = settings
    return out


def extract(sources=None, results=None):
    sources = sources or Sources()
    results = results or json.loads(results_evidence.SUPPLEMENT.read_text())
    evidence = {"schema": SCHEMA, "results_supplement_sha256": digest(results_evidence.SUPPLEMENT),
                "resampling": extract_resampling(sources, results)}
    evidence["sources"] = dict(sorted(sources.hashes.items()))
    evidence["source_count"] = len(evidence["sources"])
    return evidence


def load_inputs():
    from analysis import study_article_render as render

    results = json.loads(results_evidence.SUPPLEMENT.read_text())
    require(results.get("schema") == results_evidence.SCHEMA, "Unknown results supplement schema")
    article = json.loads(SUPPLEMENT.read_text())
    require(article.get("schema") == SCHEMA, "Unknown article supplement schema")
    require(article["results_supplement_sha256"] == digest(results_evidence.SUPPLEMENT),
            "Article supplement was extracted against a different results supplement; rerun --refresh")
    return render, results, render.load_design(), article


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refresh", action="store_true", help="Read local sources and replace the article supplement")
    mode.add_argument("--write", action="store_true", help="Render article includes, values and figures")
    mode.add_argument("--check", action="store_true", help="Verify generated article outputs (default)")
    parser.add_argument("--check-sources", action="store_true", help="Also re-extract from local sources")
    args = parser.parse_args(argv)
    if args.refresh:
        SUPPLEMENT.parent.mkdir(parents=True, exist_ok=True)
        SUPPLEMENT.write_text(serialize(extract()))
        print(f"Wrote {rel(SUPPLEMENT)}", flush=True)
        return
    render, results, design, article = load_inputs()
    if args.write:
        render.write_outputs(results, design, article)
        print("Wrote article includes, values and figures", flush=True)
    render.check_outputs(results, design, article)
    if args.check_sources:
        require(serialize(extract(results=results)) == SUPPLEMENT.read_text(),
                "Article supplement differs from re-extracted local sources")
        print("Article supplement reproduced from local sources", flush=True)
    print("Article evidence validated", flush=True)


if __name__ == "__main__":
    main()
