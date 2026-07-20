"""Reserve-process dynamics for interbank contagion models."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def simulate_reserves(
    A: ArrayLike,
    L: ArrayLike,
    mu: ArrayLike,
    sigma: ArrayLike,
    X0: ArrayLike,
    dt: float,
    T: float,
    *,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Simulate bank reserves with Euler–Maruyama (diffusion only for now).

    The reserve of bank ``i`` follows

        dX_t^i = mu^i dt + sigma^i dW_t^i - sum_j a_ij l_ij dN_t^j

    The jump / default term is currently forced to zero. Contagion losses
    will be added in a later step.

    This helper does **not** detect defaults or absorb paths. For
    first-passage defaults with post-default absorption (frozen at the
    hitting state), use ``simulate_contagion`` in ``contagion.default``.

    Parameters
    ----------
    A, L :
        ``N x N`` adjacency and loss-given-default matrices (unused while
        jumps are disabled; validated for shape consistency).
    mu, sigma, X0 :
        Per-bank drift, diffusion, and initial reserves (length ``N``, or
        scalars broadcast to all banks).
    dt, T :
        Time step and horizon. The number of steps is ``floor(T / dt)``.

    Returns
    -------
    X : ndarray, shape (n_steps + 1, N)
        Reserve paths for all banks, including the initial condition at
        time 0.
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
    mu_arr = np.broadcast_to(np.asarray(mu, dtype=np.float64), (n,)).copy()
    sigma_arr = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (n,)).copy()
    x0_arr = np.broadcast_to(np.asarray(X0, dtype=np.float64), (n,)).copy()

    n_steps = int(T // dt)
    path = np.empty((n_steps + 1, n), dtype=np.float64)
    path[0] = x0_arr

    if n_steps == 0:
        return path

    rng = np.random.default_rng(seed)
    # Vectorized over banks: one Wiener increment per bank per step.
    d_w = rng.normal(loc=0.0, scale=np.sqrt(dt), size=(n_steps, n))
    drift = mu_arr * dt
    diffusion = sigma_arr * d_w
    # Jump term sum_j a_ij l_ij dN_t^j left at zero for this stage.
    jumps = 0.0

    increments = drift + diffusion - jumps
    path[1:] = x0_arr + np.cumsum(increments, axis=0)
    return path
