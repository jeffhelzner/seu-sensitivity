"""Exploratory item-effects extension of the SEU choice model: data, bases, simulation and summaries.

Exploratory and not preregistered; adds no decision. Specification:
applications/seu_sensitivity_study/EXPLORATORY_ITEM_EFFECTS_20261202.md. Pure functions only: no Stan sampler, no
provider call, no file writes. Models: M0 is the frozen ``h_m01_size_assessment_anchored``; M1-M3 are the new
``h_m01_item_effects*`` files.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
from scipy.linalg import null_space

from .config import MODELS, build_cells

MODEL_FILES = {
    "M0": "h_m01_size_assessment_anchored",
    "M1": "h_m01_item_effects",
    "M2": "h_m01_item_effects_menu",
    "M3": "h_m01_item_effects_size_by_arm",
}
#: Provisional prior scales of the specification (sections 4.1, 4.3, 4.4).
PRIORS = {"prior_tau_sd": 0.1, "prior_sigma_menu_sd": 0.3, "prior_sigma_arm_menu_sd": 0.3,
          "prior_sigma_size_sd": 0.1}
#: Frozen primary priors (Amendment 2 and the frozen model), used by the NumPy prior predictive only.
PRIMARY_PRIORS = {"gamma0_mean": 2.5, "gamma0_sd": 0.5, "gamma_sd": 0.5, "gamma_size_sd": 0.2,
                  "sigma_cell_sd": 0.3}
ARM_SLUGS = tuple(model.slug for model in MODELS)
_CELLS = {cell.cell_id: cell for cell in build_cells(["venture", "hiring"])}


def arm_index(cell_id: str) -> int:
    """0-based canonical arm index of a cell."""
    return [model.name for model in MODELS].index(_CELLS[cell_id].model_name)


def task_of(cell_id: str) -> str:
    return _CELLS[cell_id].pool_id


def is_matched(preparation: Mapping[str, Any]) -> bool:
    return "task_hiring" in preparation["design_columns"]


def blocks(data: Mapping[str, Any], preparation: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Item blocks with their constrained orthonormal bases (specification section 4.2).

    Pools: one block per arm over all items, constrained against both family indicators and one pooled
    within-family-centred eta. Matched: one block per arm and task over that task's items, constrained against the
    task indicator and the task's centred eta. Order: arms in canonical order, then (matched) venture task before
    hiring task.
    """
    eta = np.asarray(data["eta"], dtype=float)
    item_ids = list(preparation["item_ids"])
    family_of = {item["id"]: item["family"] for item in preparation["predictive_reference"]["items"]}
    families = np.array([family_of[item] for item in item_ids])
    cell_ids = list(preparation["cell_ids"])
    if eta.shape != (len(cell_ids), len(item_ids)):
        raise ValueError("eta must be cells x items")
    if is_matched(preparation):
        task_family = dict(preparation["source_families"])
        keys = [(arm, task) for arm in range(len(ARM_SLUGS)) for task in ("venture", "hiring")]
    else:
        task_family = None
        keys = [(arm, None) for arm in range(len(ARM_SLUGS))]
    result = []
    for arm, task in keys:
        rows = [j for j, cell in enumerate(cell_ids)
                if arm_index(cell) == arm and (task is None or task_of(cell) == task)]
        if not rows:
            raise ValueError(f"No retained cells for arm {ARM_SLUGS[arm]} task {task}")
        columns = (np.arange(len(item_ids)) if task is None
                   else np.flatnonzero(families == task_family[task]))
        values = eta[rows][:, columns]
        if not np.all(values == values[0]):
            raise ValueError(f"eta differs across the cells of arm {ARM_SLUGS[arm]} on its block items")
        values = values[0]
        block_families = families[columns]
        names = sorted(set(block_families))
        indicators = np.column_stack([(block_families == name).astype(float) for name in names])
        centred = values.copy()
        for name in names:
            mask = block_families == name
            centred[mask] -= values[mask].mean()
        constraint = np.column_stack([indicators, centred])
        if np.linalg.matrix_rank(constraint) != constraint.shape[1]:
            raise ValueError(f"Constraint span is rank deficient for arm {ARM_SLUGS[arm]} task {task}")
        local = null_space(constraint.T)
        basis = np.zeros((len(item_ids), local.shape[1]))
        basis[columns] = local
        eta_tilde = np.zeros(len(item_ids))
        eta_tilde[columns] = centred
        result.append({"arm": arm, "task": task, "columns": columns, "families": names, "basis": basis,
                       "eta_tilde": eta_tilde, "size": len(columns),
                       "var_eta": float(np.dot(centred, centred) / len(columns))})
    if len({block["basis"].shape[1] for block in result}) != 1:
        raise ValueError("Every block must have the same free dimension")
    return result


def menu_index(preparation: Mapping[str, Any]) -> Dict[str, int]:
    """1-based Stan index of each (task-specific) menu among the retained observations."""
    return {menu: index for index, menu in
            enumerate(sorted({row["problem_id"] for row in preparation["observations"]}), 1)}


def stan_data(model: str, data: Mapping[str, Any], preparation: Mapping[str, Any], *,
              save_observation_quantities: bool, y: Sequence[int] | None = None,
              priors: Mapping[str, float] = PRIORS) -> Dict[str, Any]:
    """Stan input for M0 (frozen fields only) or M1-M3, optionally with replacement choices."""
    if model not in MODEL_FILES:
        raise ValueError(f"Unknown model {model}")
    output = {key: data[key] for key in ("J", "K", "R", "P", "eta", "utility_values", "M_total", "cell", "I",
                                         "y", "s", "X", "M_per_cell")}
    if y is not None:
        y = [int(value) for value in y]
        sizes = np.asarray(data["I"]).sum(axis=1)
        if len(y) != data["M_total"] or min(y) < 1 or np.any(np.asarray(y) > sizes):
            raise ValueError("Replacement choices must index each menu's active alternatives")
        output["y"] = y
    if model == "M0":
        return output
    block_list = blocks(data, preparation)
    output.update(
        A=len(ARM_SLUGS),
        arm_of_cell=[arm_index(cell) + 1 for cell in preparation["cell_ids"]],
        NB=len(block_list), Q=int(block_list[0]["basis"].shape[1]),
        block_arm=[block["arm"] + 1 for block in block_list],
        B=[block["basis"].tolist() for block in block_list],
        eta_tilde=[block["eta_tilde"].tolist() for block in block_list],
        block_size=[block["size"] for block in block_list],
        prior_tau_sd=float(priors["prior_tau_sd"]),
        save_observation_quantities=int(bool(save_observation_quantities)),
    )
    if model == "M2":
        menus = menu_index(preparation)
        output.update(G=len(menus), menu_of_obs=[menus[row["problem_id"]] for row in preparation["observations"]],
                      prior_sigma_menu_sd=float(priors["prior_sigma_menu_sd"]),
                      prior_sigma_arm_menu_sd=float(priors["prior_sigma_arm_menu_sd"]))
    if model == "M3":
        output["prior_sigma_size_sd"] = float(priors["prior_sigma_size_sd"])
    return output


class Design:
    """Vectorized view of one fit's retained observations for forward simulation and summaries."""

    def __init__(self, data: Mapping[str, Any], preparation: Mapping[str, Any]):
        self.data, self.preparation = data, preparation
        self.observations = preparation["observations"]
        self.eta = np.asarray(data["eta"], dtype=float)
        self.cell = np.asarray(data["cell"], dtype=int) - 1
        self.s = np.asarray(data["s"], dtype=float)
        self.X = np.asarray(data["X"], dtype=float)
        self.y = np.asarray(data["y"], dtype=int)
        incidence = np.asarray(data["I"], dtype=int)
        if len(self.observations) != len(self.cell) or incidence.shape != (len(self.cell), data["R"]):
            raise ValueError("Assembly-report observations must align with stacked rows")
        cell_ids = preparation["cell_ids"]
        self.arm_of_cell = np.array([arm_index(cell) for cell in cell_ids])
        self.arm = self.arm_of_cell[self.cell]
        menus = menu_index(preparation)
        self.menu = np.array([menus[row["problem_id"]] - 1 for row in self.observations])
        self.G = len(menus)
        self.blocks = blocks(data, preparation)
        self.groups = {}
        for size in sorted(set(incidence.sum(axis=1))):
            rows = np.flatnonzero(incidence.sum(axis=1) == size)
            columns = np.array([np.flatnonzero(incidence[row]) for row in rows])
            values = self.eta[self.cell[rows][:, None], columns]
            maximizer = values == values.max(axis=1, keepdims=True)  # exact, as in the A4 checks
            self.groups[int(size)] = {"rows": rows, "columns": columns, "maximizer": maximizer}
        for row, observation in enumerate(self.observations):
            if cell_ids[self.cell[row]] != observation["cell_id"]:
                raise ValueError("Stacked cell index disagrees with the assembly report")
        pairs = {}
        for row, observation in enumerate(self.observations):
            pairs.setdefault((observation["cell_id"], observation["problem_id"]), {})[observation["presentation_id"]] = row
        complete = [value for value in pairs.values() if set(value) == {1, 2}]
        self.pair_first = np.array([value[1] for value in complete])
        self.pair_second = np.array([value[2] for value in complete])

    def chosen_columns(self, y: np.ndarray) -> np.ndarray:
        """Item column chosen in each row, for choices y (1-based, rows last axis)."""
        y = np.asarray(y, dtype=int)
        result = np.empty(y.shape, dtype=int)
        for group in self.groups.values():
            rows = group["rows"]
            result[..., rows] = np.take_along_axis(
                np.broadcast_to(group["columns"], y.shape[:-1] + group["columns"].shape),
                (y[..., rows] - 1)[..., None], axis=-1)[..., 0]
        return result

    def statistics(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """Pooled maximizer share and same-item fraction over complete presentation pairs."""
        y = np.asarray(y, dtype=int)
        hits = np.empty(y.shape, dtype=bool)
        for group in self.groups.values():
            rows = group["rows"]
            chosen = (y[..., rows] - 1)[..., None]
            hits[..., rows] = np.take_along_axis(
                np.broadcast_to(group["maximizer"], y.shape[:-1] + group["maximizer"].shape), chosen, axis=-1)[..., 0]
        columns = self.chosen_columns(y)
        return {"maximizer_share": hits.mean(axis=-1),
                "same_item_fraction": (columns[..., self.pair_first] == columns[..., self.pair_second]).mean(axis=-1)}

    def item_deviation(self, tau: Sequence[float], z: Sequence[np.ndarray]) -> np.ndarray:
        """Arm x item deviation matrix from block scales and standard-normal block coordinates."""
        deviation = np.zeros((len(ARM_SLUGS), self.eta.shape[1]))
        for block, scale, coordinates in zip(self.blocks, tau, z):
            deviation[block["arm"]] += scale * (block["basis"] @ np.asarray(coordinates, dtype=float))
        return deviation

    def log_alpha_obs(self, truth: Mapping[str, Any]) -> np.ndarray:
        """Per-row log sensitivity under a truth (M0-M3 structure)."""
        ell = np.asarray(truth["ell"], dtype=float)
        if "gamma_size_arm" in truth:
            slope = np.asarray(truth["gamma_size_arm"], dtype=float)[self.arm]
        else:
            slope = float(truth["gamma_size"])
        value = ell[self.cell] + slope * self.s
        if truth.get("sigma_menu"):
            value = value + truth["sigma_menu"] * np.asarray(truth["u_menu"])[self.menu]
        if truth.get("sigma_arm_menu"):
            value = value + truth["sigma_arm_menu"] * np.asarray(truth["v_arm_menu"])[self.menu, self.arm]
        return value

    def simulate(self, log_alpha_obs: np.ndarray, deviation: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One dataset of choices (1-based sorted-active index) by the Gumbel-max rule."""
        alpha = np.exp(np.asarray(log_alpha_obs, dtype=float))
        working = self.eta + deviation[self.arm_of_cell]
        y = np.empty(len(alpha), dtype=int)
        for group in self.groups.values():
            rows, columns = group["rows"], group["columns"]
            values = working[self.cell[rows][:, None], columns]
            logits = alpha[rows, None] * (values - values.max(axis=1, keepdims=True))
            y[rows] = np.argmax(logits + rng.gumbel(size=logits.shape), axis=1) + 1
        return y

    def alignment_r2(self, tau: Sequence[float], z: Sequence[np.ndarray]) -> np.ndarray:
        """Draw-level within-family alignment share for each block (specification section 3)."""
        return np.array([block["var_eta"] / (block["var_eta"] + scale**2 * float(np.dot(c, c)) / block["size"])
                         for block, scale, c in zip(self.blocks, tau, z)])
