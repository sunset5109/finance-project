"""Synthetic CDS spread generation from reserves and network defaults."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def defaulted_neighbor_counts(
    A: ArrayLike,
    defaulted: ArrayLike,
) -> NDArray[np.float64]:
    """Return the number of already-defaulted neighbors for each bank.

    Parameters
    ----------
    A :
        ``N x N`` adjacency matrix (``a_ij = 1`` if ``i`` is exposed to ``j``).
    defaulted :
        Boolean mask of length ``N``, or ``(T, N)`` over time.
    """
    a = np.asarray(A, dtype=np.float64)
    d = np.asarray(defaulted, dtype=np.float64)
    if d.ndim == 1:
        return a @ d
    if d.ndim == 2:
        # (T, N) @ (N, N)^T -> counts[t, i] = sum_j a_ij * defaulted[t, j]
        return d @ a.T
    raise ValueError(f"defaulted must be 1-D or 2-D, got shape {d.shape}")


def default_intensity(
    X: ArrayLike,
    A: ArrayLike,
    defaulted: ArrayLike,
    *,
    alpha: float = 1.0,
    beta: float = 0.75,
) -> NDArray[np.float64]:
    """Default-intensity proxy decreasing in reserves, rising in neighbor defaults.

    .. math::

        \\lambda_t^i
        =
        \\exp(-\\alpha X_t^i)\\,(1 + \\beta\\, n_t^i)

    where ``n_t^i`` is the number of bank ``i``'s already-defaulted neighbors
    under the current adjacency ``A``.
    """
    if alpha < 0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")
    if beta < 0:
        raise ValueError(f"beta must be non-negative, got {beta}")

    x = np.asarray(X, dtype=np.float64)
    n_nbr = defaulted_neighbor_counts(A, defaulted)
    if n_nbr.shape != x.shape:
        raise ValueError(
            f"neighbor counts shape {n_nbr.shape} must match X shape {x.shape}"
        )
    return np.exp(-alpha * x) * (1.0 + beta * n_nbr)


def spread_from_intensity(
    X: ArrayLike,
    X_bar: ArrayLike,
    intensity: ArrayLike,
    *,
    kappa: float = 0.05,
    delta: float = 0.5,
) -> NDArray[np.float64]:
    """Map intensity (and relative reserve weakness) to a CDS spread level.

    .. math::

        h^i(X^i, \\bar X, \\lambda^i)
        =
        \\kappa\\,\\lambda^i\\,
        \\exp\\bigl(-\\delta (X^i - \\bar X)\\bigr)

    Spreads rise with intensity and when bank ``i`` is weaker than the
    cross-sectional mean reserve ``\\bar X``.
    """
    if kappa <= 0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    if delta < 0:
        raise ValueError(f"delta must be non-negative, got {delta}")

    x = np.asarray(X, dtype=np.float64)
    x_bar = np.asarray(X_bar, dtype=np.float64)
    lam = np.asarray(intensity, dtype=np.float64)
    return kappa * lam * np.exp(-delta * (x - x_bar))


def generate_cds_spreads(
    paths: ArrayLike,
    A: ArrayLike,
    default_times: ArrayLike,
    dt: float,
    *,
    alpha: float = 1.0,
    beta: float = 0.75,
    kappa: float = 0.05,
    delta: float = 0.5,
    noise_std: float = 0.0,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Generate synthetic CDS spread paths aligned with reserve trajectories.

    .. math::

        S_t^i = h^i(X_t^i, \\bar X_t, \\lambda_t^i) + \\varepsilon_t^i

    with Gaussian noise ``\\varepsilon_t^i ~ N(0, \\sigma_\\varepsilon^2)``.

    Parameters
    ----------
    paths :
        Reserve paths of shape ``(n_steps + 1, N)``.
    A :
        ``N x N`` exposure adjacency.
    default_times :
        First default time for each bank (``np.inf`` if solvent).
    dt :
        Simulation step used to align ``default_times`` with path indices.
    noise_std :
        Standard deviation of additive Gaussian observation noise.

    Returns
    -------
    spreads : ndarray, shape (n_steps + 1, N)
    """
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if noise_std < 0:
        raise ValueError(f"noise_std must be non-negative, got {noise_std}")

    x = np.asarray(paths, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"paths must be 2-D (time, bank), got shape {x.shape}")
    n_steps_plus, n = x.shape
    tau = np.asarray(default_times, dtype=np.float64)
    if tau.shape != (n,):
        raise ValueError(
            f"default_times shape {tau.shape} must be ({n},)"
        )

    times = np.arange(n_steps_plus, dtype=np.float64) * dt
    defaulted = np.isfinite(tau)[None, :] & (times[:, None] >= tau[None, :])

    x_bar = x.mean(axis=1, keepdims=True)
    lam = default_intensity(x, A, defaulted, alpha=alpha, beta=beta)
    spreads = spread_from_intensity(x, x_bar, lam, kappa=kappa, delta=delta)

    if noise_std > 0:
        rng = np.random.default_rng(seed)
        spreads = spreads + rng.normal(0.0, noise_std, size=spreads.shape)

    return spreads
