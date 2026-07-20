"""Tests for default detection and contagion losses."""

from __future__ import annotations

import numpy as np
import pytest

from contagion.default import simulate_contagion
from contagion.dynamics import simulate_reserves
from contagion.network import complete_graph


N = 5
DT = 0.01
T = 1.0


def test_simulate_contagion_shapes_and_monotonic_counts():
    a = complete_graph(N)
    l = np.full((N, N), 0.2, dtype=float)
    np.fill_diagonal(l, 0.0)
    mu = np.zeros(N)
    sigma = np.full(N, 0.5)
    x0 = np.full(N, 0.3)

    paths, tau, counts = simulate_contagion(a, l, mu, sigma, x0, DT, T, seed=1)
    n_steps = int(T // DT)

    assert paths.shape == (n_steps + 1, N)
    assert tau.shape == (N,)
    assert counts.shape == (n_steps + 1,)
    assert counts.dtype == np.int64
    assert np.all(counts[:-1] <= counts[1:])
    assert counts[-1] == np.isfinite(tau).sum()
    for i, t_def in enumerate(tau):
        if np.isfinite(t_def):
            step = int(round(t_def / DT))
            assert paths[step, i] <= 0.0
            if step > 0:
                assert paths[step - 1, i] > 0.0


def test_complete_graph_default_triggers_visible_contagion_losses():
    """On K_5 with aggressive risk, a default imposes lagged LGD on counterparties.

    Compare identical Brownian paths with contagion LGD vs zero LGD. After the
    first default at step k, step k+1 must show an extra reserve drop equal to
    the exposure column of the defaulted bank(s).
    """
    a = complete_graph(N)
    lgd = 0.35
    l = np.full((N, N), lgd, dtype=float)
    np.fill_diagonal(l, 0.0)
    l_zero = np.zeros((N, N), dtype=float)

    # Low reserves + high volatility make at least one default likely.
    mu = np.full(N, -0.05)
    sigma = np.full(N, 0.9)
    x0 = np.full(N, 0.15)

    found = False
    for seed in range(500):
        paths_c, tau, _ = simulate_contagion(
            a, l, mu, sigma, x0, DT, T, seed=seed
        )
        paths_0, _, _ = simulate_contagion(
            a, l_zero, mu, sigma, x0, DT, T, seed=seed
        )

        if not np.isfinite(tau).any():
            continue

        first_time = float(np.min(tau[np.isfinite(tau)]))
        k = int(round(first_time / DT))
        if k >= int(T // DT):
            # Need a next step at which to observe the lagged loss.
            continue

        defaulted_at_k = np.isfinite(tau) & np.isclose(tau, first_time)
        exposure = a.astype(float) * l
        expected_loss = exposure @ defaulted_at_k.astype(float)

        # Contagion is applied at the next step only.
        np.testing.assert_allclose(paths_c[k], paths_0[k], atol=1e-12)
        observed_extra_drop = paths_0[k + 1] - paths_c[k + 1]
        # Defaulted names are absorbed in paths_c, so compare only solvent banks.
        solvent_at_k = ~defaulted_at_k
        np.testing.assert_allclose(
            observed_extra_drop[solvent_at_k],
            expected_loss[solvent_at_k],
            atol=1e-12,
        )

        counterparties = solvent_at_k & (expected_loss > 0)
        assert counterparties.any(), "expected contagion losses on neighbors"
        assert np.all(paths_c[k + 1, counterparties] < paths_0[k + 1, counterparties])
        found = True
        break

    assert found, "no seeded path produced a default with a following timestep"


def test_defaulted_reserves_are_absorbed_and_never_recover():
    """Once tau^i is hit, X^i is frozen at the default value for all later t."""
    a = complete_graph(N)
    l = np.full((N, N), 0.35, dtype=float)
    np.fill_diagonal(l, 0.0)
    mu = np.full(N, -0.05)
    sigma = np.full(N, 0.9)
    x0 = np.full(N, 0.15)

    found = False
    for seed in range(500):
        paths, tau, _ = simulate_contagion(a, l, mu, sigma, x0, DT, T, seed=seed)
        if not np.isfinite(tau).any():
            continue

        for i, t_def in enumerate(tau):
            if not np.isfinite(t_def):
                continue
            step = int(round(t_def / DT))
            assert paths[step, i] <= 0.0
            # Frozen at the realized crossing value (may be < 0 from overshoot).
            frozen_value = paths[step, i]
            np.testing.assert_allclose(
                paths[step:, i],
                frozen_value,
                atol=0.0,
                rtol=0.0,
                err_msg=f"bank {i} drifted after default at t={t_def}",
            )
            assert np.all(paths[step:, i] <= 0.0)
            assert not np.any(paths[step + 1 :, i] > 0.0)
        found = True
        break

    assert found, "no seeded path produced a default to test absorption"


def test_no_contagion_matches_pure_diffusion_when_no_defaults():
    a = complete_graph(N)
    l = np.full((N, N), 0.5, dtype=float)
    np.fill_diagonal(l, 0.0)
    mu = np.full(N, 0.1)
    sigma = np.full(N, 0.05)
    x0 = np.full(N, 5.0)
    seed = 42

    paths_c, tau, counts = simulate_contagion(
        a, l, mu, sigma, x0, DT, T, seed=seed
    )
    paths_d = simulate_reserves(a, l, mu, sigma, x0, DT, T, seed=seed)

    assert np.all(np.isinf(tau))
    assert np.all(counts == 0)
    np.testing.assert_allclose(paths_c, paths_d)
