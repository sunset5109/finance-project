"""Tests for interbank exposure network generators."""

from __future__ import annotations

import numpy as np
import pytest

from contagion.network import (
    complete_graph,
    core_periphery,
    erdos_renyi,
    generate_lgd_matrix,
    scale_free,
    star_graph,
)


N = 12
N_CORE = 4
P = 0.35
M = 2
LGD_MEAN = 0.45
LGD_STD = 0.1
SEED = 7


def _assert_square_bool(a: np.ndarray, n: int) -> None:
    assert a.shape == (n, n)
    assert a.dtype == bool


def _assert_no_self_loops(a: np.ndarray) -> None:
    assert not np.any(np.diag(a))


def _assert_symmetric(a: np.ndarray) -> None:
    assert np.array_equal(a, a.T)


@pytest.mark.parametrize(
    "builder,kwargs",
    [
        (complete_graph, {}),
        (star_graph, {}),
        (erdos_renyi, {"p": P, "seed": SEED}),
        (core_periphery, {"n_core": N_CORE}),
        (scale_free, {"m": M, "seed": SEED}),
    ],
)
def test_adjacency_shape_dtype_and_no_self_loops(builder, kwargs):
    a = builder(N, **kwargs)
    _assert_square_bool(a, N)
    _assert_no_self_loops(a)


@pytest.mark.parametrize(
    "builder,kwargs",
    [
        (complete_graph, {}),
        (star_graph, {}),
        (erdos_renyi, {"p": P, "seed": SEED}),
        (core_periphery, {"n_core": N_CORE}),
        (scale_free, {"m": M, "seed": SEED}),
    ],
)
def test_undirected_topologies_are_symmetric(builder, kwargs):
    a = builder(N, **kwargs)
    _assert_symmetric(a)


def test_complete_graph_is_fully_connected():
    a = complete_graph(N)
    assert a.sum() == N * (N - 1)
    assert np.all(a | np.eye(N, dtype=bool))


def test_star_graph_center_and_leaves():
    a = star_graph(N)
    assert a.sum() == 2 * (N - 1)
    assert np.all(a[0, 1:])
    assert np.all(a[1:, 0])
    assert not np.any(a[1:, 1:])


def test_core_periphery_structure():
    a = core_periphery(N, N_CORE)
    core = a[:N_CORE, :N_CORE]
    peri = a[N_CORE:, N_CORE:]
    expected_core = complete_graph(N_CORE)
    assert np.array_equal(core, expected_core)
    assert not np.any(peri)
    assert np.all(a[:N_CORE, N_CORE:])
    assert np.all(a[N_CORE:, :N_CORE])


def test_erdos_renyi_reproducible_with_seed():
    a1 = erdos_renyi(N, P, seed=SEED)
    a2 = erdos_renyi(N, P, seed=SEED)
    a3 = erdos_renyi(N, P, seed=SEED + 1)
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, a3)


def test_scale_free_edge_count_matches_barabasi_albert():
    # BA starts with m nodes and adds (N - m) nodes each bringing m edges.
    a = scale_free(N, M, seed=SEED)
    expected_undirected_edges = M * (N - M)
    assert a.sum() == 2 * expected_undirected_edges


@pytest.mark.parametrize(
    "builder,kwargs",
    [
        (complete_graph, {}),
        (star_graph, {}),
        (erdos_renyi, {"p": P, "seed": SEED}),
        (core_periphery, {"n_core": N_CORE}),
        (scale_free, {"m": M, "seed": SEED}),
    ],
)
def test_lgd_zero_where_adjacency_zero_and_positive_on_edges(builder, kwargs):
    a = builder(N, **kwargs)
    lgd = generate_lgd_matrix(a, LGD_MEAN, LGD_STD, seed=SEED)

    assert lgd.shape == (N, N)
    assert lgd.dtype == np.float64
    assert np.all(lgd[~a] == 0.0)
    if a.any():
        assert np.all(lgd[a] > 0.0)


def test_lgd_allows_asymmetry_on_symmetric_adjacency():
    a = complete_graph(5)
    lgd = generate_lgd_matrix(a, LGD_MEAN, LGD_STD, seed=SEED)
    # Independent draws per directed exposure need not be symmetric.
    assert not np.allclose(lgd, lgd.T)
