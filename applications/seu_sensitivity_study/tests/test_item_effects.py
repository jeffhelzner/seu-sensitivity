"""Tests for the exploratory item-effects library (specification EXPLORATORY_ITEM_EFFECTS_20261202.md)."""

import json
from pathlib import Path

import numpy as np
import pytest

from applications.seu_sensitivity_study import item_effects as ie
from applications.seu_sensitivity_study.config import build_cells

ROOT = Path(__file__).resolve().parents[3]
PREPARED = ROOT / "applications/seu_sensitivity_study/results/post_collection_audit_20261010_v1/prepared"
ITEMS = {"startup": ["S1", "S2", "S3", "S4", "S5"], "procurement": ["P1", "P2", "P3", "P4"]}


def synthetic(seed=0):
    """A small venture-shaped design: 18 canonical cells, two families, menus of size 2 and 4, two presentations."""
    rng = np.random.default_rng(seed)
    cell_ids = [cell.cell_id for cell in build_cells(["venture"])]
    item_ids = ITEMS["startup"] + ITEMS["procurement"]
    arm_eta = rng.uniform(0.1, 0.9, size=(6, len(item_ids)))
    eta = np.array([arm_eta[ie.arm_index(cell)] for cell in cell_ids])
    menus = [("M1", ["S1", "S3"]), ("M2", ["S2", "S4", "S5", "S1"]), ("M3", ["P1", "P2", "P3", "P4"]),
             ("M4", ["P2", "P4"]), ("M5", ["S5", "S2"])]
    observations, incidence, cells, sizes = [], [], [], []
    for j, cell in enumerate(cell_ids):
        for menu, order in menus:
            for presentation, shown in ((1, order), (2, order[::-1])):
                observations.append({"cell_id": cell, "problem_id": menu, "presentation_id": presentation,
                                     "item_order": shown})
                incidence.append([int(item in order) for item in item_ids])
                cells.append(j + 1)
                sizes.append(len(order))
    mean_size = float(np.mean(sizes))
    data = {"J": len(cell_ids), "K": 3, "R": len(item_ids), "P": 7, "eta": eta.tolist(),
            "utility_values": [0.0, 0.5, 1.0], "M_total": len(cells), "cell": cells, "I": incidence,
            "y": [1] * len(cells), "s": [size - mean_size for size in sizes], "X": np.zeros((18, 7)).tolist(),
            "M_per_cell": [2 * len(menus)] * 18}
    preparation = {"cell_ids": cell_ids, "item_ids": item_ids, "observations": observations,
                   "design_columns": ["model_x"] * 7,
                   "predictive_reference": {"items": [{"id": item, "family": family}
                                                      for family, members in ITEMS.items() for item in members]}}
    return data, preparation


def real(group):
    directory = PREPARED / group
    if not (directory / "stan_data_size.json").exists():
        pytest.skip("Prepared production inputs are local and git-ignored")
    return (json.loads((directory / "stan_data_size.json").read_text()),
            json.loads((directory / "stan_data_size_assembly_report.json").read_text()))


def check_block(block, families):
    basis, columns = block["basis"], block["columns"]
    outside = np.setdiff1d(np.arange(basis.shape[0]), columns)
    assert np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-10)
    assert np.allclose(basis[outside], 0)
    for name in block["families"]:
        assert np.allclose(basis.T @ (families == name).astype(float), 0, atol=1e-10)
    assert np.allclose(basis.T @ block["eta_tilde"], 0, atol=1e-10)
    assert basis.shape[1] == block["size"] - len(block["families"]) - 1


def test_synthetic_blocks_satisfy_the_constraints():
    data, preparation = synthetic()
    families = np.array(["startup"] * 5 + ["procurement"] * 4)
    block_list = ie.blocks(data, preparation)
    assert [block["arm"] for block in block_list] == list(range(6))
    for block in block_list:
        check_block(block, families)


@pytest.mark.parametrize("group,count,free", [("pools/venture", 6, 57), ("pools/hiring", 6, 57),
                                              ("matched_rq5", 12, 22)])
def test_production_blocks_have_the_specified_dimensions(group, count, free):
    data, preparation = real(group)
    family_of = {item["id"]: item["family"] for item in preparation["predictive_reference"]["items"]}
    families = np.array([family_of[item] for item in preparation["item_ids"]])
    block_list = ie.blocks(data, preparation)
    assert len(block_list) == count and {block["basis"].shape[1] for block in block_list} == {free}
    for block in block_list:
        check_block(block, families)


def test_alignment_share_is_the_regression_r2_with_unit_slope():
    data, preparation = synthetic(1)
    design = ie.Design(data, preparation)
    rng = np.random.default_rng(2)
    tau = rng.uniform(0.05, 0.3, size=len(design.blocks))
    z = [rng.normal(size=block["basis"].shape[1]) for block in design.blocks]
    deviation = design.item_deviation(tau, z)
    shares = design.alignment_r2(tau, z)
    for index, block in enumerate(design.blocks):
        columns = block["columns"]
        cell_row = [ie.arm_index(cell) for cell in preparation["cell_ids"]].index(block["arm"])
        working = (design.eta[cell_row] + deviation[block["arm"]])[columns]
        families = np.array([("startup" if item.startswith("S") else "procurement")
                             for item in np.array(preparation["item_ids"])[columns]])
        indicators = np.column_stack([(families == name).astype(float) for name in block["families"]])
        regressors = np.column_stack([indicators, block["eta_tilde"][columns]])
        coefficients, *_ = np.linalg.lstsq(regressors, working, rcond=None)
        fitted = regressors @ coefficients
        centred = working - indicators @ np.linalg.lstsq(indicators, working, rcond=None)[0]
        r2 = 1 - np.sum((working - fitted) ** 2) / np.sum(centred**2)
        assert coefficients[-1] == pytest.approx(1.0, abs=1e-10)
        assert shares[index] == pytest.approx(r2, abs=1e-10)


def test_constraint_removes_the_alpha_deviation_symmetry():
    data, preparation = synthetic(3)
    block = ie.blocks(data, preparation)[0]
    rng = np.random.default_rng(4)
    delta = 0.2 * block["basis"] @ rng.normal(size=block["basis"].shape[1])
    eta = np.asarray(data["eta"])[0]
    alpha, t = 7.0, 1.6
    moved = t * delta + (t - 1) * block["eta_tilde"]
    logits, moved_logits = alpha * (eta + delta), alpha / t * (eta + moved)
    for family in ITEMS.values():
        columns = [preparation["item_ids"].index(item) for item in family]
        difference = logits[columns] - moved_logits[columns]
        assert np.allclose(difference, difference[0])
    residual = moved - block["basis"] @ (block["basis"].T @ moved)
    assert np.linalg.norm(residual) > 1e-3


def test_eta_must_be_shared_across_an_arms_cells():
    data, preparation = synthetic()
    data["eta"][1][0] += 0.01
    with pytest.raises(ValueError, match="eta differs"):
        ie.blocks(data, preparation)


def test_simulator_reproduces_softmax_probabilities():
    data, preparation = synthetic(5)
    design = ie.Design(data, preparation)
    rng = np.random.default_rng(6)
    tau = np.full(len(design.blocks), 0.1)
    z = [rng.normal(size=block["basis"].shape[1]) for block in design.blocks]
    deviation = design.item_deviation(tau, z)
    log_alpha = np.full(data["M_total"], np.log(6.0))
    draws = np.array([design.simulate(log_alpha, deviation, rng) for _ in range(4000)])
    row = next(index for index, size in enumerate(np.asarray(data["I"]).sum(axis=1)) if size == 4)
    columns = np.flatnonzero(data["I"][row])
    values = design.eta[design.cell[row], columns] + deviation[design.arm[row], columns]
    probability = np.exp(6.0 * values) / np.exp(6.0 * values).sum()
    frequency = np.bincount(draws[:, row] - 1, minlength=4) / len(draws)
    assert np.all(np.abs(frequency - probability) < 4 * np.sqrt(probability * (1 - probability) / len(draws)) + 1e-3)


def test_statistics_use_exact_maxima_and_complete_pairs():
    data, preparation = synthetic(7)
    design = ie.Design(data, preparation)
    best = np.array([1 + int(np.argmax(design.eta[design.cell[row], np.flatnonzero(data["I"][row])]))
                     for row in range(data["M_total"])])
    statistics = design.statistics(best)
    assert statistics["maximizer_share"] == 1.0 and statistics["same_item_fraction"] == 1.0
    assert len(design.pair_first) == 18 * 5


def test_production_statistics_reproduce_the_reported_values():
    data, preparation = real("pools/venture")
    statistics = ie.Design(data, preparation).statistics(np.asarray(data["y"]))
    assert round(float(statistics["maximizer_share"]), 4) == 0.9183
    assert round(float(statistics["same_item_fraction"]), 3) == 0.863


def test_stan_data_by_model():
    data, preparation = synthetic()
    m0 = ie.stan_data("M0", data, preparation, save_observation_quantities=True)
    assert set(m0) == {"J", "K", "R", "P", "eta", "utility_values", "M_total", "cell", "I", "y", "s", "X",
                       "M_per_cell"}
    m2 = ie.stan_data("M2", data, preparation, save_observation_quantities=False, y=[2] * data["M_total"])
    assert m2["y"] == [2] * data["M_total"] and m2["save_observation_quantities"] == 0
    assert m2["G"] == 5 and len(m2["menu_of_obs"]) == data["M_total"] and m2["prior_sigma_menu_sd"] == 0.3
    assert m2["arm_of_cell"] == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6]
    assert ie.stan_data("M3", data, preparation, save_observation_quantities=True)["prior_sigma_size_sd"] == 0.1
    with pytest.raises(ValueError, match="Replacement choices"):
        ie.stan_data("M1", data, preparation, save_observation_quantities=False, y=[5] * data["M_total"])
