from __future__ import annotations

import numpy as np
import pytest

from isinglib import Problem, generators
from isinglib.analysis import coupling_order
from isinglib.topology import grid


def clusters(sizes: tuple[int, ...], seed: int = 0) -> tuple[Problem, np.ndarray]:
    """Strong couplings inside each cluster, weak ones between, spins shuffled; and each spin's cluster."""
    rng = np.random.default_rng(seed)
    label = np.repeat(np.arange(len(sizes)), sizes)
    n = label.size
    inside = label[:, None] == label[None, :]
    j = np.triu(np.where(inside, rng.choice([-1.0, 1.0], (n, n)), 0.05 * rng.standard_normal((n, n))), 1)
    shuffle = rng.permutation(n)
    return Problem(j + j.T).permute(shuffle), label[shuffle]


def bandwidth(problem: Problem) -> int:
    i, k = np.nonzero(problem.j)
    return int(np.max(np.abs(i - k)))


@pytest.mark.parametrize("method", ["spectral", "rcm"])
def test_the_order_is_a_permutation(method: str) -> None:
    problem, _ = clusters((5, 7, 4))
    order = coupling_order(problem, method=method)
    assert np.array_equal(np.sort(order), np.arange(problem.n))


def test_spectral_puts_two_clusters_in_two_blocks() -> None:
    problem, label = clusters((12, 18))
    ordered = label[coupling_order(problem)]
    assert np.count_nonzero(np.diff(ordered)) == 1


def test_spectral_orders_separate_components_one_after_the_other() -> None:
    j = np.zeros((7, 7))
    j[[0, 3, 5], [3, 5, 0]] = j[[3, 5, 0], [0, 3, 5]] = 1.0  # a triangle on 0, 3, 5
    j[[1, 4], [4, 6]] = j[[4, 6], [1, 4]] = -1.0  # a path through 1, 4, 6; spin 2 alone
    order = coupling_order(Problem(j))
    assert set(order[:3]) == {0, 3, 5}
    assert set(order[3:6]) == {1, 4, 6}
    assert order[6] == 2


def test_rcm_narrows_the_band_of_a_shuffled_grid() -> None:
    lattice = generators.pm_one(grid(10, 10), rng=0)
    shuffled = lattice.permute(np.random.default_rng(1).permutation(lattice.n))
    assert bandwidth(shuffled) > 50
    assert bandwidth(shuffled.permute(coupling_order(shuffled, method="rcm"))) <= 15


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="method"):
        coupling_order(Problem(np.zeros((3, 3))), method="fiedler")
