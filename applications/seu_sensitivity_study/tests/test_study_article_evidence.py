"""Offline tests for the article evidence exporter and renderer (portable evidence only)."""

import copy
import json
import re

import pytest
import yaml

from analysis import item_effects_evidence as item_effects_module
from analysis import study_article_evidence as article_module
from analysis import study_article_render as render
from analysis import study_results_evidence as results_module
from analysis import study_results_render as results_render

PAPER = render.PAPER
META = re.compile(r"\{\{< meta ((?:rv|av|iv)(?:\.[A-Za-z0-9_]+)+) >\}\}")
INCLUDE = re.compile(r"\{\{< include ([A-Za-z0-9_./-]+\.qmd) >\}\}")


@pytest.fixture(scope="module")
def results():
    return json.loads(results_module.SUPPLEMENT.read_text())


@pytest.fixture(scope="module")
def design():
    return render.load_design()


@pytest.fixture(scope="module")
def article():
    return json.loads(article_module.SUPPLEMENT.read_text())


@pytest.fixture(scope="module")
def values():
    return {**yaml.safe_load(render.VALUES.read_text()), **yaml.safe_load(results_render.VALUES.read_text()),
            **yaml.safe_load(item_effects_module.VALUES.read_text())}


def paper_sources():
    return sorted(path for path in PAPER.rglob("*.qmd") if "_generated" not in path.parts and "_output" not in path.parts)


def test_article_outputs_render_exactly(results, design, article):
    render.check_outputs(results, design, article)


def test_results_report_outputs_are_untouched(results):
    results_render.check_outputs(results)


def test_article_supplement_is_bound_to_the_results_supplement(article):
    assert article["schema"] == article_module.SCHEMA
    assert article["results_supplement_sha256"] == results_module.digest(results_module.SUPPLEMENT)


def test_resampling_is_exploratory_and_adds_no_decision(article):
    resampling = article["resampling"]
    assert resampling["exploratory"] is True and resampling["preregistered"] is False
    assert resampling["decision_count"] == 0
    assert resampling["specification"]["path"].endswith("EXPLORATORY_POSITION_STABLE_RESAMPLING_20261114.md")
    assert results_module.digest(results_module.ROOT / resampling["specification"]["path"]) == resampling["specification"]["sha256"]


def test_resampling_agrees_with_results_supplement_and_decision_rule(results, article):
    for pool in render.POOLS:
        article_module.check_against_results(pool, article["resampling"]["pools"][pool]["estimands"], results)


def test_resampling_check_rejects_a_changed_label(results, article):
    estimands = copy.deepcopy(article["resampling"]["pools"]["venture"]["estimands"])
    estimands["rq6_gamma_size"]["by_fit"]["seed_01"]["decision"] = "detected_negative"
    with pytest.raises(ValueError, match="decision rule"):
        article_module.check_against_results("venture", estimands, results)


def test_resampling_summaries_recompute_from_the_fits(article):
    for pool in render.POOLS:
        value = article["resampling"]["pools"][pool]
        subsets = value["subsets"]
        draws = [label for label, subset in subsets.items() if label != render.ALL and not subset["duplicate_of"]]
        assert len(draws) == 20 and sorted(subsets[label]["seed"] for label in draws) == list(range(1, 21))
        assert all(subsets[label]["balanced"] and subsets[label]["menus"] == subsets[draws[0]]["menus"] for label in draws)
        assert subsets[render.ALL]["menus"] == value["eligible"]["menus_stable_everywhere"]
        changed = {label: 0 for label in [render.ALL, *draws]}
        for row in value["estimands"].values():
            primary, summary = row["primary"], row["balanced_draws"]
            fits = [row["by_fit"][label] for label in draws]
            assert summary["draws"] == 20 == sum(summary["decisions"].values())
            assert summary["same_decision_as_primary"] == sum(fit["decision"] == primary["decision"] for fit in fits)
            assert summary["same_sign_as_primary"] == sum(fit["median_sign"] == primary["median_sign"] for fit in fits)
            assert summary["median_min"] == min(fit["median"] for fit in fits)
            assert summary["median_max"] == max(fit["median"] for fit in fits)
            for label in changed:
                fit = row["by_fit"][label]
                changed[label] += fit["decision"] != primary["decision"] or fit["median_sign"] != primary["median_sign"]
        assert changed == value["estimands_changed_from_primary"]["by_fit"]


def test_openai_rows_are_exact_reversals_in_every_subset(article):
    for pool in render.POOLS:
        estimands = article["resampling"]["pools"][pool]["estimands"]
        mini, openai = estimands["rq1_gpt_4o_mini_minus_gpt_4o"], estimands["rq1_openai_flagship_minus_small"]
        for label, row in mini["by_fit"].items():
            assert row["median"] == pytest.approx(-openai["by_fit"][label]["median"], abs=1e-12)


def test_observed_table_matches_the_report_pool_shares(results):
    values = results_render.build_values(results)["rv"]
    observed = render.observed_by_arm(results)
    for pool in render.POOLS:
        arms = observed[pool].values()
        pooled = results_render.pct(sum(arm["maximizer"] for arm in arms), sum(arm["observations"] for arm in arms))
        assert pooled == values[pool][f"maximizer_{pool}"]
        assert sum(arm["observations"] for arm in arms) == sum(
            cell["observations"] for cell in results["ceiling"][pool]["cells"].values())


def test_robustness_matrix_covers_the_26_decisions(results):
    rows = render.robustness(results)
    assert len(rows) == results["multiplicity"]["primary_decision_count"] == 26
    primary = {(group, row["id"]): row["decision"] for group in render.GROUPS for row in results_render.primary_rows(results, group)}
    for row in rows:
        assert row["labels"]["primary"] == primary[(row["group"], row["id"])]
        assert all(row["labels"][check] is not None for check in render.CHECKS)
        assert (row["labels"]["position_stable_subset"] is None) == (row["group"] == "matched_rq5")
    stable_changes = {pool: sum(row["labels"]["position_stable_subset"] != row["labels"]["primary"]
                                for row in rows if row["group"] == pool) for pool in render.POOLS}
    assert stable_changes == {pool: sum(item["decision_changed"] for item in results["stable"]["pools"][pool]["comparison"])
                              for pool in render.POOLS}


def test_arm_table_uses_the_staged_request_settings(design):
    rows = {row["name"]: row for row in render.arm_settings(design)}
    assert list(rows) == list(render.MODELS)
    assert rows["claude-sonnet-4-5"]["endpoint"] == rows["claude-sonnet-4-5-thinking"]["endpoint"]
    assert rows["claude-sonnet-4-5-thinking"]["reasoning"].startswith("thinking budget")
    changed = copy.deepcopy(design)
    changed["cells"][0]["settings"]["temperature"] = 0.7
    with pytest.raises(ValueError, match="differ between cells"):
        render.arm_settings(changed)


def test_every_paper_meta_reference_resolves_to_a_scalar(values):
    for path in paper_sources():
        for key in META.findall(path.read_text()):
            node = values
            for part in key.split("."):
                node = node[part]
            assert isinstance(node, (str, int, float)) and not isinstance(node, bool), (path.name, key)


# The exploratory item-effects values (iv.*) add no decision and are kept apart from the preregistered results:
# they may be quoted only in the exploratory subsection of section 8 (from its heading on), its appendix and the
# conduct appendix.
IV_FILES = {"_appendix_item_effects.qmd", "_appendix_a.qmd"}
IV_SECTION_START = {"_08_robustness.qmd": "{#sec-item-effects}"}


def test_item_effects_values_are_quoted_only_in_the_exploratory_sections():
    for path in paper_sources():
        text = path.read_text()
        if path.name in IV_SECTION_START:
            text = text.split(IV_SECTION_START[path.name], 1)[0]
        elif path.name in IV_FILES:
            continue
        quoted = [key for key in META.findall(text) if key.startswith("iv.")]
        assert not quoted, (path.name, quoted)


def test_every_paper_include_exists():
    for path in paper_sources():
        for target in INCLUDE.findall(path.read_text()):
            assert (PAPER / target).resolve().exists(), (path.name, target)


def test_generated_includes_are_all_used_by_the_paper():
    used = {target for path in paper_sources() for target in INCLUDE.findall(path.read_text())}
    assert {f"_generated/{path.name}" for path in render.INCLUDES.glob("*.qmd")} <= used


# Frozen design constants and structural numbers that the article prose may state directly (the results-report
# allowlist plus the exploratory specification's seed and draw count and the AI model versions named in the
# AI-use statement, and the excluded insurance domain's preregistered screening value). Anything else must come
# from the generated values files.
ALLOWED_NUMBERS = {
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "15", "16", "18", "20", "24", "26", "27", "36",
    "40", "42", "60", "95", "140", "280", "400", "2026", "0.05", "0.052", "0.10", "0.2", "0.3", "0.35", "0.5", "0.50", "0.65",
    "1.0", "0.30", "0.95", "1.01", "1.05", "1.25", "2.5", "4.5", "5.2", "5.5", "10%", "25%", "30%", "90%", "95%",
}
MARKDOWN_BLOCK_START = re.compile(r"^(?:>|#|[-+*] |\d+[.)] )")


def prose(text):
    """Article text with comments, shortcodes, math, code, links, cross-references and citations removed."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    if text.startswith("---\n"):
        text = text.split("\n---\n", 1)[1]
    text = META.sub(" ", text)
    text = INCLUDE.sub(" ", text)
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.S)
    text = re.sub(r"\$[^$\n]+\$", " ", text)
    text = re.sub(r"`[^`\n]+`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"\{#[^}]*\}", " ", text)
    text = re.sub(r"\[\[MISSING:.*?\]\]", " ", text, flags=re.S)
    text = re.sub(r"@(?:sec|tbl|fig|eq)-[a-z0-9-]+", " ", text)
    text = re.sub(r"@[a-z]+\d{4}", " ", text)
    return text


def test_paper_prose_contains_no_hand_typed_result_numbers():
    for path in paper_sources():
        numbers = re.findall(r"(?<![A-Za-z_\-.\d])\d[\d,]*(?:\.\d+)?%?", prose(path.read_text()))
        unexpected = sorted({number.rstrip(",") for number in numbers} - ALLOWED_NUMBERS)
        assert not unexpected, f"{path.name}: numbers not generated or allowlisted as design constants: {unexpected}"


def test_paper_does_not_quote_values_that_markdown_would_alter(values):
    """A quoted value is parsed as Markdown: a leading '>' (as in '>0.999') is dropped as a block quote marker."""
    for path in paper_sources():
        for key in META.findall(path.read_text()):
            node = values
            for part in key.split("."):
                node = node[part]
            assert not MARKDOWN_BLOCK_START.match(str(node)), (path.name, key, node)


def test_article_values_are_safe_to_quote():
    def walk(node, key):
        if isinstance(node, dict):
            for name, value in node.items():
                yield from walk(value, f"{key}.{name}")
        else:
            yield key, node
    unsafe = [key for key, value in walk(yaml.safe_load(render.VALUES.read_text())["av"], "av")
              if MARKDOWN_BLOCK_START.match(str(value))]
    assert not unsafe, unsafe


def test_prose_filter_flags_a_typed_number_and_passes_allowed_ones():
    assert re.findall(r"\d[\d,]*(?:\.\d+)?%?", prose("Sensitivity rose by 3.31 in @tbl-arms and {{< meta rv.n.fits >}}.")) == ["3.31"]
    assert prose("<!-- 1,000 words -->\nText [[MISSING: 99 items]] @manski2004").split() == ["Text"]
