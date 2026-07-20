"""Default detection and contagion loss propagation."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def simulate_contagion(
    A: ArrayLike,
    L: ArrayLike,
    mu: ArrayLike,
    sigma: ArrayLike,
    X0: ArrayLike,
    dt: float,
    T: float,
    *,
    seed: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Simulate reserves with first-passage defaults and lagged contagion.

    Bank ``i`` defaults at the first time ``tau^i`` when ``X_t^i <= 0``.
    If bank ``j`` defaults at time index ``k``, each counterparty ``i`` with
    ``a_ij = 1`` is charged loss ``a_ij * l_ij`` at step ``k + 1`` (not
    retroactively at ``k``).

    **Absorption.** Once ``tau^i`` is recorded, bank ``i``'s reserve is
    **frozen at its realized default value** ``X_{tau^i}^i`` (the Euler
    state at first crossing, which may be slightly negative due to
    discrete overshoot) for all later times. We do **not** clamp to 0:
    freezing the hitting state keeps the path continuous at ``tau^i``,
    preserves overshoot information, and matches absorbing Brownian
    motion stopped at the discrete hitting point. Defaulted banks no
    longer receive drift, diffusion, or further contagion marks.

    The time loop is required for path-dependent defaults; updates at
    each step remain vectorized over banks (no Python loop over ``i``).

    Parameters
    ----------
    A, L :
        ``N x N`` adjacency and loss-given-default matrices.
    mu, sigma, X0 :
        Per-bank drift, volatility, and initial reserves (length ``N`` or
        scalars).
    dt, T :
        Time step and horizon. Number of steps is ``floor(T / dt)``.

    Returns
    -------
    paths : ndarray, shape (n_steps + 1, N)
        Reserve trajectories including time 0. Defaulted banks are flat
        after ``tau^i``.
    default_times : ndarray, shape (N,)
        First default time ``tau^i`` for each bank; ``np.inf`` if solvent.
    default_counts : ndarray, shape (n_steps + 1,)
        Cumulative number of defaulted banks at each timestep.
    """
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if T < 0:
        raise ValueError(f"T must be non-negative, got {T}")

    a_arr = np.asarray(A)
    l_arr = np.asarray(L, dtype=np.float64)
    if a_arr.ndim != 2 or a_arr.shape[0] != a_arr.shape[1]:
        raise ValueError(f"A must be square, got shape {a_arr.shape}")
    if l_arr.shape != a_arr.shape:
        raise ValueError(
            f"L shape {l_arr.shape} must match A shape {a_arr.shape}"
        )

    n = a_arr.shape[0]
    exposure = np.asarray(a_arr, dtype=np.float64) * l_arr
    mu_arr = np.broadcast_to(np.asarray(mu, dtype=np.float64), (n,)).copy()
    sigma_arr = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (n,)).copy()
    x0_arr = np.broadcast_to(np.asarray(X0, dtype=np.float64), (n,)).copy()

    n_steps = int(T // dt)
    paths = np.empty((n_steps + 1, n), dtype=np.float64)
    default_times = np.full(n, np.inf, dtype=np.float64)
    default_counts = np.zeros(n_steps + 1, dtype=np.int64)
    solvent = np.ones(n, dtype=bool)

    paths[0] = x0_arr
    newly_defaulted = solvent & (paths[0] <= 0.0)
    if newly_defaulted.any():
        default_times[newly_defaulted] = 0.0
        solvent[newly_defaulted] = False
    default_counts[0] = int(np.count_nonzero(~solvent))
    # Losses from defaults at step k are applied when forming step k + 1.
    pending_loss = exposure @ newly_defaulted.astype(np.float64)

    if n_steps == 0:
        return paths, default_times, default_counts

    rng = np.random.default_rng(seed)
    d_w = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_steps, n))

    for k in range(n_steps):
        # Vectorized over banks: only solvent names evolve; defaulted are absorbed.
        proposed = paths[k] + mu_arr * dt + sigma_arr * d_w[k] - pending_loss
        paths[k + 1] = np.where(solvent, proposed, paths[k])

        newly_defaulted = solvent & (paths[k + 1] <= 0.0)
        if newly_defaulted.any():
            default_times[newly_defaulted] = (k + 1) * dt
            solvent[newly_defaulted] = False
        default_counts[k + 1] = int(np.count_nonzero(~solvent))
        pending_loss = exposure @ newly_defaulted.astype(np.float64)

    return paths, default_times, default_counts
