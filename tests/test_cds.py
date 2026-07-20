"""Tests for synthetic CDS spread generation."""

from __future__ import annotations

import numpy as np
import pytest

from contagion.cds import (
    default_intensity,
    generate_cds_spreads,
    spread_from_intensity,
)
from contagion.default import simulate_contagion
from contagion.network import complete_graph


N = 5
DT = 0.01
T = 1.0


@pytest.fixture
def n5_complete_system():
    """Small N=5 complete-graph setup matching the Prompt 4 contagion example."""
    a = complete_graph(N)
    lgd = 0.35
    l = np.full((N, N), lgd, dtype=float)
    np.fill_diagonal(l, 0.0)
    mu = np.full(N, -0.05)
    sigma = np.full(N, 0.9)
    x0 = np.full(N, 0.15)
    return a, l, mu, sigma, x0


def test_intensity_rises_when_reserve_falls():
    a = complete_graph(N)
    defaulted = np.zeros(N, dtype=bool)
    high = default_intensity(np.full(N, 1.0), a, defaulted, alpha=1.0, beta=0.75)
    low = default_intensity(np.full(N, 0.1), a, defaulted, alpha=1.0, beta=0.75)
    assert np.all(low > high)


def test_intensity_rises_after_neighbor_defaults():
    a = complete_graph(N)
    x = np.full(N, 0.5)
    none_defaulted = np.zeros(N, dtype=bool)
    one_defaulted = np.zeros(N, dtype=bool)
    one_defaulted[0] = True

    lam0 = default_intensity(x, a, none_defaulted, alpha=1.0, beta=0.75)
    lam1 = default_intensity(x, a, one_defaulted, alpha=1.0, beta=0.75)

    # Counterparties of bank 0 see a higher intensity; bank 0 has no self-loop.
    assert lam1[0] == pytest.approx(lam0[0])
    assert np.all(lam1[1:] > lam0[1:])


def test_h_is_monotonic_in_intensity_and_relative_weakness():
    x = np.array([0.5, 0.5])
    x_bar = 0.5
    low_lam = np.array([0.2, 0.2])
    high_lam = np.array([0.8, 0.8])
    assert np.all(
        spread_from_intensity(x, x_bar, high_lam)
        > spread_from_intensity(x, x_bar, low_lam)
    )

    weak = np.array([0.2, 0.2])
    strong = np.array([0.8, 0.8])
    lam = np.array([0.5, 0.5])
    assert np.all(
        spread_from_intensity(weak, x_bar, lam)
        > spread_from_intensity(strong, x_bar, lam)
    )


def test_cds_rises_as_reserves_fall_and_after_connected_default(n5_complete_system):
    """Integration check on the Prompt 4 N=5 complete-graph example."""
    a, l, mu, sigma, x0 = n5_complete_system

    found = False
    for seed in range(500):
        paths, tau, _ = simulate_contagion(
            a, l, mu, sigma, x0, DT, T, seed=seed
        )
        if not np.isfinite(tau).any():
            continue

        first_time = float(np.min(tau[np.isfinite(tau)]))
        k = int(round(first_time / DT))
        if k < 2 or k >= int(T // DT):
            continue

        defaulted_at_k = np.isfinite(tau) & np.isclose(tau, first_time)
        survivors = ~defaulted_at_k
        if not survivors.any():
            continue

        # Noise off so the structural CDS signal is deterministic given paths.
        spreads = generate_cds_spreads(
            paths,
            a,
            tau,
            DT,
            alpha=1.0,
            beta=1.0,
            kappa=0.05,
            delta=0.5,
            noise_std=0.0,
            seed=0,
        )

        # Pick a surviving counterparty that was connected to a newly defaulted bank.
        i = int(np.flatnonzero(survivors)[0])
        j = int(np.flatnonzero(defaulted_at_k)[0])
        assert a[i, j]

        # 1) Spreads rise as this bank's reserve falls (pre-contagion window).
        # Compare early vs later pre-default period for bank i.
        early = slice(0, max(k // 2, 1))
        late = slice(max(k // 2, 1), k)
        if paths[late, i].mean() < paths[early, i].mean():
            assert spreads[late, i].mean() > spreads[early, i].mean()
        else:
            # If reserves did not fall on average, require negative correlation
            # between path and spread over the pre-default window.
            window = slice(0, k)
            corr = np.corrcoef(paths[window, i], spreads[window, i])[0, 1]
            assert corr < 0

        # 2) Holding the structural mapping fixed, turning on the neighbor default
        #    raises bank i's intensity/spread even at the same reserve level.
        x_at_k = paths[k]
        x_bar = float(x_at_k.mean())
        defaulted_before = np.isfinite(tau) & (tau < first_time)
        defaulted_after = defaulted_before | defaulted_at_k

        lam_before = default_intensity(
            x_at_k, a, defaulted_before, alpha=1.0, beta=1.0
        )
        lam_after = default_intensity(
            x_at_k, a, defaulted_after, alpha=1.0, beta=1.0
        )
        s_before = spread_from_intensity(x_at_k, x_bar, lam_before)
        s_after = spread_from_intensity(x_at_k, x_bar, lam_after)
        assert s_after[i] > s_before[i]

        # Full path should also show a higher CDS for i at the default time
        # than just before, once the neighbor is marked defaulted.
        assert spreads[k, i] > spreads[k - 1, i] or paths[k, i] < paths[k - 1, i]

        found = True
        break

    assert found, "no seeded N=5 path produced a usable connected default event"


def test_generate_cds_spreads_shape_and_noise(n5_complete_system):
    a, l, mu, sigma, x0 = n5_complete_system
    paths, tau, _ = simulate_contagion(a, l, mu, sigma, x0, DT, T, seed=7)
    clean = generate_cds_spreads(
        paths, a, tau, DT, noise_std=0.0, seed=1
    )
    noisy = generate_cds_spreads(
        paths, a, tau, DT, noise_std=0.01, seed=1
    )
    assert clean.shape == paths.shape
    assert noisy.shape == paths.shape
    assert not np.allclose(clean, noisy)
