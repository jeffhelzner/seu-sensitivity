"""Offline tests for the exploratory item-effects evidence exporter and report (portable supplement only)."""

import copy
import json
import math
import re

import pytest
import yaml

from analysis import item_effects_evidence as ie

REPORT = ie.REPORT / "03_item_effects.qmd"
RESULTS_SUPPLEMENT = ie.REPORT / "data/results_evidence.json"
META = re.compile(r"\{\{< meta ([a-z]+(?:\.[A-Za-z0-9_]+)+) >\}\}")
INCLUDE = re.compile(r"\{\{< include (_item_effects/[a-z0-9_]+\.qmd) >\}\}")
# Structural numbers and fixed rule constants that the prose may state directly: phase, section, list and point
# numbers, the size of the decision family, model names (Sonnet 4.5), dates, interval levels, and the Pareto-k and
# prior-percentile thresholds. Every result must come from the generated values file.
ALLOWED_NUMBERS = {"1", "2", "3", "4", "5", "6", "7", "8", "26", "4.5", "2026", "90%", "95%", "5%", "0.7", "97.5"}
GROUP_KEYS = {"venture": "venture", "hiring": "hiring", "matched": "matched_rq5"}


@pytest.fixture(scope="module")
def evidence():
    return json.loads(ie.SUPPLEMENT.read_text())


@pytest.fixture(scope="module")
def values():
    return yaml.safe_load(ie.VALUES.read_text())


def lookup(values, key):
    node = values
    for part in key.split("."):
        node = node[part]
    return node


def prose(text):
    """Report text with front matter, shortcodes, math, code, links and cross-references removed."""
    text = text.split("\n---\n", 1)[1]
    text = META.sub(" ", text)
    text = INCLUDE.sub(" ", text)
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.S)
    text = re.sub(r"\$[^$\n]+\$", " ", text)
    text = re.sub(r"`[^`\n]+`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"\{#[^}]*\}", " ", text)
    text = re.sub(r"@(?:sec|tbl|fig|eq)-[a-z0-9-]+", " ", text)
    return text


# ------------------------------------------------------------------------------------------- generated outputs

def test_supplement_renders_exactly(evidence):
    ie.check_outputs(evidence)


def test_every_meta_reference_is_generated_and_scalar(values):
    keys = META.findall(REPORT.read_text())
    assert keys, "The report must quote generated values"
    for key in keys:
        assert key.startswith("iv."), f"{key}: the report quotes only its own generated values"
        value = lookup(values, key)
        assert isinstance(value, (str, int, float)) and not isinstance(value, bool), key


def test_includes_exist_and_are_all_used():
    used = set(INCLUDE.findall(REPORT.read_text()))
    present = {f"_item_effects/{path.name}" for path in ie.INCLUDES.glob("*.qmd")}
    assert used == present


def test_prose_contains_no_hand_typed_result_numbers():
    text = prose(REPORT.read_text())
    numbers = re.findall(r"(?<![A-Za-z_\-.\d])\d[\d,]*(?:\.\d+)?%?", text)
    unexpected = sorted({number.rstrip(",") for number in numbers} - ALLOWED_NUMBERS)
    assert not unexpected, f"Numbers not generated or allowlisted as structural constants: {unexpected}"


def test_corrupted_supplement_is_rejected(evidence):
    changed = copy.deepcopy(evidence)
    changed["phase3"]["groups"]["venture"]["estimands"][0]["models"]["M1"]["median"] += 0.01
    with pytest.raises(ValueError):
        ie.check_outputs(changed)


def test_outputs_never_touch_the_results_report():
    from analysis import study_results_render as results

    ours = {ie.SUPPLEMENT, ie.VALUES, ie.FIGURE_MANIFEST, ie.INCLUDES}
    theirs = {results.VALUES, results.FIGURE_MANIFEST, results.INCLUDES, results.REPORT / "data/results_evidence.json"}
    assert not ours & theirs
    assert all(name.startswith("item_effects_") for name in ie.FIGURE_NAMES)
    assert not set(ie.FIGURE_NAMES) & set(results.FIGURE_NAMES)


# ------------------------------------------------------------------------------------------- provenance

def test_supplement_records_sources_with_hashes(evidence):
    assert evidence["schema"] == ie.SCHEMA
    assert evidence["source_count"] == len(evidence["sources"])
    assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in evidence["sources"].values())
    assert all(not path.startswith("/") for path in evidence["sources"])
    for path, value in ie.PINNED.items():
        assert evidence["sources"][path] == value, path


def test_superseded_analysis_and_erroneous_ceilings_are_never_used(evidence):
    superseded = f"{ie.rel(ie.FITS)}/analysis/"
    assert not [path for path in evidence["sources"] if path.startswith(superseded)]
    assert "ceiling" not in evidence["phase2"]
    assert evidence["ceiling_corrected"]["rows"]


def test_superseded_folder_is_refused():
    sources = ie.Sources()
    with pytest.raises(ValueError):
        sources.record(ie.FITS / "analysis/phase3_report.json", "0" * 64)


def test_pinned_hash_mismatch_is_refused():
    sources = ie.Sources()
    path = next(iter(ie.PINNED))
    with pytest.raises(ValueError):
        sources.record(ie.ROOT / path, "f" * 64)


def test_phase3_fit_records_cover_every_fit(evidence):
    fits = evidence["phase3"]["fits"]
    assert len(fits) == len(ie.PHASE3_FITS) == 16
    assert {row["model"] for row in fits if row["status"] != "completed_sampler_passed"} == {"M2"}
    unlisted = [row for row in fits if not row["in_phase3_sampler_list"]]
    assert {row["variant"] for row in unlisted} == {"presentation_1", "presentation_2"} and len(unlisted) == 6
    assert all(row["settings"]["iter_sampling"] == ie.SAMPLING and row["settings"]["seed"] == 20261010 for row in fits)


def test_recorded_script_hashes_are_disclosed(evidence):
    for row in evidence["recorded_scripts"].values():
        assert row["recorded"] != row["current"]
        assert evidence["sources"][row["script"]] == row["current"]


# ------------------------------------------------------------------------------------------- consistency

def test_m0_rows_equal_the_results_supplement(evidence):
    results = json.loads(RESULTS_SUPPLEMENT.read_text())
    for group, key in GROUP_KEYS.items():
        canonical = {row["id"]: row for row in results["decisions"][key]}
        for row in ie.slot_rows(evidence, group):
            name = "rq6_gamma_size" if row["estimand"] == "size_slope" else row["estimand"]
            reference, m0 = canonical[name], row["models"]["M0"]
            for field in ("median", "lower_90", "upper_90"):
                assert math.isclose(reference[field], m0[field], abs_tol=1e-12), (group, name, field)
            assert reference["decision"] == m0["decision"], (group, name)


def test_decision_rule_reproduces_every_label(evidence):
    for group in ie.GROUPS:
        for row in ie.slot_rows(evidence, group):
            for model, value in row["models"].items():
                if value.get("status") != "available":
                    continue
                excludes = value["lower_90"] > 0 or value["upper_90"] < 0
                practical = abs(value["median"]) > row["rope_half_width"]
                expected = ("not_detected" if not (excludes and practical)
                            else "detected_positive" if value["median"] > 0 else "detected_negative")
                assert value["decision"] == expected, (group, row["estimand"], model)


def test_family_has_26_named_slots_and_matched_slope_is_not_one(evidence):
    slots = ie.named_slots(evidence)
    assert len(slots) == 26
    assert ("matched", "size_slope") not in {(group, row["estimand"]) for group, row in slots}
    assert sum(row["models"]["M0"]["decision"] != "not_detected" for _, row in slots) == 17


def test_arm_levels_cover_every_arm_and_task(evidence):
    for group in ie.GROUPS:
        levels = evidence["phase3"]["arm_levels"][group]
        assert set(levels) == {ie.level_key(arm, task) for arm, task in ie.arm_keys(group)}
        for value in levels.values():
            for model in ("M0", "M1"):
                assert value[model]["lower_90"] < value[model]["median"] < value[model]["upper_90"]


# ------------------------------------------------------------------------------------------- pre-declared rules

def test_changed_labels_are_the_documented_annotations(evidence):
    changed = {model: {(group, row["estimand"]) for group, row in ie.changed_slots(evidence, model)}
               for model in ("M1", "M3", "M1H")}
    assert changed["M1"] == {("venture", "rq1_claude_sonnet_4_5_minus_gpt_4o"), ("venture", "size_slope"),
                             ("hiring", "size_slope"), ("matched", "rq5_o3_mini_hiring_minus_procurement")}
    assert changed["M3"] == {("venture", "rq1_claude_sonnet_4_5_minus_gpt_4o"),
                             ("venture", "rq1_claude_sonnet_4_5_thinking_minus_gpt_4o")}
    assert changed["M1H"] == set()


def test_m1h_is_annotated_against_m1_not_m0():
    row = {"models": {"M0": {"status": "available", "decision": "detected_positive"},
                      "M1": {"status": "available", "decision": "not_detected"},
                      "M1H": {"status": "available", "decision": "not_detected"}}}
    assert ie.annotation(row, "M1") == "item-effect-sensitive"
    assert ie.annotation(row, "M1H") is None
    row["models"]["M1H"]["decision"] = "detected_positive"
    assert ie.annotation(row, "M1H") == "prior-sensitive under H"
    assert ie.annotation({"models": {"M0": row["models"]["M0"], "M2": {"status": "unavailable"}}}, "M2") is None


def test_saved_report_annotation_bug_is_what_the_erratum_describes(evidence):
    flagged = {(group, row["estimand"]) for group, row in ie.named_slots(evidence)
               if row["models"].get("M1H", {}).get("annotation")}
    assert flagged == {("venture", "rq1_claude_sonnet_4_5_minus_gpt_4o"), ("venture", "size_slope"),
                       ("hiring", "size_slope")}
    for group, estimand in flagged:
        row = next(r for r in ie.slot_rows(evidence, group) if r["estimand"] == estimand)
        assert row["models"]["M1H"]["decision"] == row["models"]["M1"]["decision"]


def test_interpretation_follows_phase2_separability(evidence):
    separable = {("venture", "claude_haiku_4_5"), ("venture", "claude_sonnet_4_5_thinking"), ("hiring", "gpt_4o"),
                 ("hiring", "claude_sonnet_4_5"), ("hiring", "claude_haiku_4_5"),
                 ("hiring", "claude_sonnet_4_5_thinking")}
    for group in ie.GROUPS:
        for arm, task in ie.arm_keys(group):
            assert (ie.separability(evidence, group, arm, task) is True) == ((group, arm) in separable)
            assert (ie.separability(evidence, group, arm, task) is None) == (arm == "o3_mini")
    for group, row in ie.named_slots(evidence):
        status = ie.interpretation(evidence, group, row["estimand"])
        arms = ie.contrast_arms(row["estimand"])
        if arms:
            assert (status == "interpreted") == all((group, arm) in separable for arm in arms), row["estimand"]
        else:
            assert status == "interpreted", row["estimand"]
    assert ie.interpretation(evidence, "matched", "size_slope") == "not a decision"


def test_discrepancy_verdict_rule():
    assert ie.discrepancy_verdict(0.0, 0.0, True, True) == "no discrepancy under M0"
    assert ie.discrepancy_verdict(0.05, 0.0, True, True) == "accounts for"
    assert ie.discrepancy_verdict(0.05, 0.0, True, False) == "reduces"
    assert ie.discrepancy_verdict(0.05, 0.01, False, True) == "reduces"
    assert ie.discrepancy_verdict(0.01, 0.02, False, True) == "does not account for"
    assert ie.outside_gap(0.5, 0.4, 0.6) == 0 and math.isclose(ie.outside_gap(0.7, 0.4, 0.6), 0.1)


def test_inside_interval_matches_the_saved_flags(evidence):
    for group in ie.GROUPS:
        value = evidence["phase3"]["groups"][group]
        for model in value["predictive"]:
            for statistic in ie.STATISTICS:
                for entry in ie.in_sample_entries(value, model, statistic).values():
                    inside = entry["q05"] <= entry["observed"] <= entry["q95"]
                    assert inside != entry["flag"], (group, model, statistic)
        for model, directions in value["held_out"]["statistics"].items():
            for direction in directions.values():
                for entry in direction.values():
                    assert (entry["q05"] <= entry["observed"] <= entry["q95"]) == entry["inside_90"]


def test_held_out_and_loo_rules():
    assert ie.held_out_better({"difference": 10.1, "se_clustered_by_menu": 5.0})
    assert not ie.held_out_better({"difference": 10.0, "se_clustered_by_menu": 5.0})
    assert ie.loo_verdict(50, 10, [0.01, 0.05]) == "improves"
    assert ie.loo_verdict(15, 10, [0.01, 0.02]) == "unresolved"
    assert ie.loo_verdict(50, 10, [0.06, 0.01]) == "unreliable (Pareto k)"


def test_note_medians_are_the_upper_middle_rule(values):
    t1 = values["iv"]["p2"]["t1"]
    note = {("venture", "M0"): "2.07", ("venture", "M1"): "0.84", ("hiring", "M0"): "1.42",
            ("hiring", "M1"): "1.02", ("matched", "M0"): "1.62", ("matched", "M1"): "0.75"}
    for (design, model), stated in note.items():
        assert t1[design][model]["dispersion_note"] == stated
    assert ie.upper_middle([1, 2, 3, 4]) == 3 and ie.upper_middle([1, 2, 3]) == 2


# ------------------------------------------------------------------------------------------- prose claims

def test_qualitative_claims_in_the_prose_hold(evidence, values):
    v3 = values["iv"]["p3"]
    groups = evidence["phase3"]["groups"]
    assert v3["held_all_better"]
    assert v3["same_item_inside_m1"] and v3["cia_flagged_all"] and v3["cia_held_outside_all"]
    for group in ie.GROUPS:
        held = groups[group]["held_out"]["statistics"]["M1"]
        inside = [held[d]["agreement_with_training_choice"]["inside_90"] for d in ie.DIRECTIONS]
        assert sorted(inside) == [False, True], group
        assert v3["verdict"][group]["same_item"] == "reduces"
        assert v3["verdict"][group]["cross_instruction"] == "reduces"
        for kind in ie.FLAG_KINDS:
            flags = groups[group]["predictive"]
            assert flags["M1"]["flags"][kind]["flagged"] < flags["M0"]["flags"][kind]["flagged"], (group, kind)
        for row in ie.loo_rows(evidence, group):
            assert row["arm_menu"]["difference"] > 0 and row["verdict"].startswith("unreliable")
    for pool in ie.POOLS:
        assert groups[pool]["predictive"]["M1"]["pool"][pool]["maximizer_fraction"]["flag"]
        slope = next(r for r in ie.slot_rows(evidence, pool) if r["estimand"] == "size_slope")
        assert slope["models"]["M1"]["lower_90"] > 0 and slope["models"]["M1"]["median"] < slope["rope_half_width"]
        assert slope["models"]["M3"]["decision"] == "detected_positive"
    assert v3["changed"]["M1H"] == 0 and v3["m1h_agrees_pools"] == "20 of 20"
    assert v3["adjusted_above_primary"].split(" of ")[0] == v3["adjusted_above_primary"].split(" of ")[1]
    ceiling = groups["matched"]["ceiling"]
    assert not [c for c in ceiling["cells_ceiling_in_all_draws_M1"] + ceiling["cells_ceiling_in_some_draws_M1"]
                if c.startswith("gpt_4o_") and not c.startswith("gpt_4o_mini")]
    assert v3["ceiling"]["pools_none"] and values["iv"]["p2"]["ceiling"]["pools_none"]


def test_alignment_claims_hold(evidence):
    blocks = {group: {(b["arm"], b["task"]): b["alignment_r2"] for b in ie.block_rows(evidence, group)}
              for group in ie.GROUPS}
    for pool, others in (("venture", ("claude_sonnet_4_5_thinking",)),
                         ("hiring", ("claude_sonnet_4_5", "claude_sonnet_4_5_thinking"))):
        haiku = blocks[pool][("claude_haiku_4_5", None)]
        for arm in others:
            assert haiku["upper"] < blocks[pool][(arm, None)]["lower"], (pool, arm)
    differences = evidence["phase3"]["groups"]["hiring"]["blocks"]["M1"]["r2_differences"]
    assert differences["claude_haiku_4_5_minus_gpt_4o"]["upper"] < 0
    for name in ("claude_sonnet_4_5_minus_gpt_4o", "claude_sonnet_4_5_thinking_minus_gpt_4o"):
        assert differences[name]["lower"] < 0 < differences[name]["upper"]
    truth_min = evidence["phase2"]["t1_truth_alignment_r2"]["min"]
    for pool in ie.POOLS:
        for arm in ("gpt_4o_mini", "claude_haiku_4_5"):
            assert blocks[pool][(arm, None)]["median"] < truth_min


def test_prior_h_claims_hold(evidence):
    errors = evidence["prior_h"]["gpt_4o_error_over_half_width"]
    halved = [key for key, row in errors.items() if abs(row["M1H"]) <= 0.6 * abs(row["M1"])]
    assert len(halved) == 2
    assert all(abs(row["M1H"]) < abs(row["M1"]) and abs(row["M1H"]) > 0.5 for row in errors.values())
    assert evidence["prior_h"]["clean"] is False


# ------------------------------------------------------------------------------------------- formatting

def test_formatting_uses_unicode_minus_and_no_negative_zero():
    assert ie.num(-0.0004) == "0.000"
    assert ie.num(-1.5, 1) == "−1.5"
    assert ie.signed(0.25, 2) == "+0.25" and ie.signed(-0.25, 2) == "−0.25"
    assert ie.ratio({"median": 0.0, "lower_90": -0.1, "upper_90": 0.1}) == "1.00 [0.90, 1.11]"
