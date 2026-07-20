"""Interbank exposure network topologies and LGD matrices."""

from __future__ import annotations

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy import stats


def _validate_n(n: int, *, min_n: int = 1) -> None:
    if not isinstance(n, (int, np.integer)) or int(n) != n:
        raise TypeError(f"N must be an integer, got {type(n)!r}")
    if n < min_n:
        raise ValueError(f"N must be >= {min_n}, got {n}")


def _empty_adjacency(n: int) -> NDArray[np.bool_]:
    return np.zeros((n, n), dtype=bool)


def complete_graph(n: int) -> NDArray[np.bool_]:
    """Return the adjacency matrix of the complete graph K_N (no self-loops)."""
    _validate_n(n, min_n=1)
    a = np.ones((n, n), dtype=bool)
    np.fill_diagonal(a, False)
    return a


def star_graph(n: int) -> NDArray[np.bool_]:
    """Return the adjacency matrix of a star with center node 0."""
    _validate_n(n, min_n=2)
    a = _empty_adjacency(n)
    a[0, 1:] = True
    a[1:, 0] = True
    return a


def erdos_renyi(n: int, p: float, *, seed: int | None = None) -> NDArray[np.bool_]:
    """Return an undirected Erdős–Rényi G(N, p) adjacency matrix."""
    _validate_n(n, min_n=1)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    graph = nx.erdos_renyi_graph(n, p, seed=seed)
    return nx.to_numpy_array(graph, dtype=bool)


def core_periphery(n: int, n_core: int) -> NDArray[np.bool_]:
    """Return a core–periphery adjacency matrix.

    The first ``n_core`` nodes form a complete core. Each periphery node is
    connected to every core node and to no other periphery node.
    """
    _validate_n(n, min_n=1)
    if not isinstance(n_core, (int, np.integer)) or int(n_core) != n_core:
        raise TypeError(f"n_core must be an integer, got {type(n_core)!r}")
    if n_core < 1 or n_core > n:
        raise ValueError(f"n_core must be in [1, N], got {n_core}")

    a = _empty_adjacency(n)
    core = slice(0, n_core)
    # Dense undirected core (no self-loops).
    a[core, core] = True
    np.fill_diagonal(a, False)
    if n_core < n:
        peri = slice(n_core, n)
        a[core, peri] = True
        a[peri, core] = True
    return a


def scale_free(n: int, m: int, *, seed: int | None = None) -> NDArray[np.bool_]:
    """Return a Barabási–Albert scale-free adjacency matrix."""
    _validate_n(n, min_n=2)
    if not isinstance(m, (int, np.integer)) or int(m) != m:
        raise TypeError(f"m must be an integer, got {type(m)!r}")
    if m < 1 or m >= n:
        raise ValueError(f"m must satisfy 1 <= m < N, got m={m}, N={n}")
    graph = nx.barabasi_albert_graph(n, m, seed=seed)
    return nx.to_numpy_array(graph, dtype=bool)


def generate_lgd_matrix(
    a: NDArray[np.bool_],
    mean: float,
    std: float,
    *,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Return an N x N loss-given-default matrix aligned with adjacency ``a``.

    Entries where ``a`` is True are drawn from a normal distribution truncated
    to positive values with the given ``mean`` and ``std``. Entries where ``a``
    is False (including the diagonal) are zero.
    """
    a_bool = np.asarray(a, dtype=bool)
    if a_bool.ndim != 2 or a_bool.shape[0] != a_bool.shape[1]:
        raise ValueError(f"A must be a square matrix, got shape {a_bool.shape}")
    if std <= 0:
        raise ValueError(f"std must be positive, got {std}")

    n = a_bool.shape[0]
    lgd = np.zeros((n, n), dtype=np.float64)
    edge_idx = np.argwhere(a_bool)
    if edge_idx.size == 0:
        return lgd

    # Truncate below at 0 so LGD is strictly positive on existing exposures.
    lower = (0.0 - mean) / std
    upper = np.inf
    rng = np.random.default_rng(seed)
    samples = stats.truncnorm.rvs(
        lower,
        upper,
        loc=mean,
        scale=std,
        size=edge_idx.shape[0],
        random_state=rng,
    )
    lgd[edge_idx[:, 0], edge_idx[:, 1]] = samples
    return lgd
