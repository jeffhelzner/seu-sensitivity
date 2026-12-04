"""Tests for the PSIS helpers of the exploratory item-effects analysis."""

import numpy as np

from applications.seu_sensitivity_study import item_effects_loo as loo

def test_psis_recovers_a_known_pareto_tail_shape():
    rng = np.random.default_rng(11)
    estimates = []
    for _ in range(5):
        draws = 1 + rng.pareto(1 / 0.7, size=16000)  # importance weights with tail shape k = 0.7
        estimates.append(loo.psis(np.log(draws))[1])
    assert 0.55 < float(np.median(estimates)) < 0.85


def test_psis_weights_are_normalized_and_light_tails_are_flagged_good():
    rng = np.random.default_rng(12)
    log_ratios = rng.normal(0, 0.3, size=8000)
    weights, khat = loo.psis(log_ratios)
    assert np.isclose(np.exp(weights).sum(), 1.0) and khat < 0.5
    assert np.exp(weights).max() <= np.exp(log_ratios - log_ratios.max()).max() / np.exp(log_ratios - log_ratios.max()).sum() * 1.000001


def test_psis_loo_matches_the_exact_answer_for_a_conjugate_model():
    rng = np.random.default_rng(13)
    y = rng.normal(1.0, 1.0, size=30)
    exact, draws = [], []
    posterior = rng.normal(y.mean(), 1 / np.sqrt(len(y)), size=20000)
    for i in range(len(y)):
        rest = np.delete(y, i)
        mean, var = rest.mean(), 1 / len(rest)
        exact.append(-0.5 * np.log(2 * np.pi * (1 + var)) - 0.5 * (y[i] - mean) ** 2 / (1 + var))
    log_lik = -0.5 * np.log(2 * np.pi) - 0.5 * (y[None, :] - posterior[:, None]) ** 2
    elpd, khat = loo.psis_loo(log_lik)
    assert np.allclose(elpd, exact, atol=0.02) and np.all(khat < 0.7)
