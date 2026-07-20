"""Tests for reserve-process Euler–Maruyama diffusion."""

from __future__ import annotations

import numpy as np
import pytest

from contagion.dynamics import simulate_reserves
from contagion.network import complete_graph, generate_lgd_matrix


N = 5
DT = 0.01
T = 1.0
N_PATHS = 8_000
MEAN_TOL = 0.05
VAR_TOL = 0.08
SEED = 123


@pytest.fixture
def exposure_system():
    a = complete_graph(N)
    l = generate_lgd_matrix(a, mean=0.4, std=0.05, seed=0)
    return a, l


def test_simulate_reserves_shape_and_initial_condition(exposure_system):
    a, l = exposure_system
    mu = np.linspace(0.01, 0.05, N)
    sigma = np.full(N, 0.2)
    x0 = np.linspace(1.0, 2.0, N)

    path = simulate_reserves(a, l, mu, sigma, x0, DT, T, seed=SEED)
    n_steps = int(T // DT)

    assert path.shape == (n_steps + 1, N)
    assert path.dtype == np.float64
    np.testing.assert_allclose(path[0], x0)


def test_diffusion_moments_match_theory_without_jumps(exposure_system):
    """With sigma > 0 and dN = 0, X_t ~ X0 + mu t + sigma W_t.

    Across Monte Carlo paths, the terminal empirical mean and variance should
    match X0 + mu T and sigma^2 T.
    """
    a, l = exposure_system
    mu = np.array([0.10, -0.05, 0.00, 0.20, -0.10], dtype=float)
    sigma = np.array([0.25, 0.40, 0.15, 0.30, 0.50], dtype=float)
    x0 = np.array([1.0, 1.5, 0.8, 2.0, 1.2], dtype=float)

    terminals = np.empty((N_PATHS, N), dtype=float)
    for k in range(N_PATHS):
        path = simulate_reserves(a, l, mu, sigma, x0, DT, T, seed=SEED + k)
        terminals[k] = path[-1]

    empirical_mean = terminals.mean(axis=0)
    empirical_var = terminals.var(axis=0, ddof=1)

    theoretical_mean = x0 + mu * T
    theoretical_var = sigma**2 * T

    np.testing.assert_allclose(
        empirical_mean, theoretical_mean, atol=MEAN_TOL, rtol=0.0
    )
    np.testing.assert_allclose(
        empirical_var, theoretical_var, atol=VAR_TOL, rtol=0.0
    )


def test_zero_volatility_is_deterministic_drift(exposure_system):
    a, l = exposure_system
    mu = np.full(N, 0.3)
    sigma = np.zeros(N)
    x0 = np.full(N, 1.0)

    path = simulate_reserves(a, l, mu, sigma, x0, DT, T, seed=SEED)
    times = np.arange(path.shape[0]) * DT
    expected = x0 + np.outer(times, mu)
    np.testing.assert_allclose(path, expected, atol=1e-12)
