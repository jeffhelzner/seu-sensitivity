"""Pareto-smoothed importance sampling for the exploratory item-effects analysis (grouped LOO).

Exploratory, not preregistered; adds no decision. Kept separate from item_effects.py, whose bytes are hash-bound
into the Phase 2 and Phase 3 launch manifests. Standard PSIS (Vehtari, Gelman and Gabry; Zhang and Stephens
generalized Pareto fit with the weak prior used in PSIS), relative efficiency 1. Pure functions.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _gpd_fit(exceedances: np.ndarray):
    """Generalized Pareto fit to sorted positive exceedances (Zhang and Stephens, with the weak prior used in PSIS)."""
    n = len(exceedances)
    grid = 30 + int(np.sqrt(n))
    b = 1 - np.sqrt(grid / (np.arange(1, grid + 1, dtype=float) - 0.5))
    b /= 3 * exceedances[int(n / 4 + 0.5) - 1]
    b += 1 / exceedances[-1]
    k = np.log1p(-b[:, None] * exceedances).mean(axis=1)
    profile = n * (np.log(-(b / k)) - k - 1)
    weights = 1 / np.exp(profile - profile[:, None]).sum(axis=1)
    keep = weights >= 10 * np.finfo(float).eps
    weights, b = weights[keep] / weights[keep].sum(), b[keep]
    b_post = float(np.sum(b * weights))
    k_post = float(np.log1p(-b_post * exceedances).mean())
    sigma = -k_post / b_post
    return (n * k_post + 10 * 0.5) / (n + 10), sigma


def psis(log_ratios: Sequence[float]):
    """Pareto-smoothed log importance weights (normalized) and the Pareto k diagnostic, relative efficiency 1."""
    x = np.asarray(log_ratios, dtype=float).copy()
    if x.ndim != 1 or x.size < 10 or not np.all(np.isfinite(x)):
        raise ValueError("PSIS requires a finite one-dimensional vector of at least 10 log ratios")
    x -= x.max()
    order = np.argsort(x)
    tail_length = int(np.ceil(min(0.2 * x.size, 3 * np.sqrt(x.size))))
    cutoff = max(x[order[-tail_length - 1]], np.log(np.finfo(float).tiny))
    tail = np.flatnonzero(x > cutoff)
    k = np.inf
    if len(tail) > 4:
        tail_order = tail[np.argsort(x[tail])]
        exceedances = np.exp(x[tail_order]) - np.exp(cutoff)
        k, sigma = _gpd_fit(exceedances)
        if np.isfinite(k) and sigma > 0:
            probabilities = np.arange(0.5, len(tail)) / len(tail)
            smoothed = (-np.log1p(-probabilities) if abs(k) < np.finfo(float).eps
                        else np.expm1(-k * np.log1p(-probabilities)) / k) * sigma
            x[tail_order] = np.log(smoothed + np.exp(cutoff))
            x[x > 0] = 0
    x -= np.log(np.sum(np.exp(x - x.max()))) + x.max()
    return x, float(k)


def psis_loo(log_likelihood: np.ndarray):
    """Leave-one-group-out expected log predictive density for each column (draws x groups) and its Pareto k."""
    log_likelihood = np.asarray(log_likelihood, dtype=float)
    elpd, khat = np.empty(log_likelihood.shape[1]), np.empty(log_likelihood.shape[1])
    for column in range(log_likelihood.shape[1]):
        weights, khat[column] = psis(-log_likelihood[:, column])
        values = weights + log_likelihood[:, column]
        elpd[column] = values.max() + np.log(np.sum(np.exp(values - values.max())))
    return elpd, khat
