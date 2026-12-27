from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee

from isinglib.dtypes import DEFAULT_INDEX_DTYPE
from isinglib.problem import Problem

__all__ = ("coupling_order",)

_METHODS = ("spectral", "rcm")


def coupling_order(problem: Problem, *, method: str = "spectral") -> np.ndarray:
    """An order of the spins that puts strongly coupled spins next to each other.

    Pass it to `Problem.permute` to renumber the spins. Drawn in that order,
    clusters in the couplings show up as blocks on the diagonal.

    - `"spectral"`: sorts the spins by the Fiedler vector of the graph with
      edge weights `|j_ij|`: the eigenvector of the second-smallest eigenvalue
      of its Laplacian. Weak couplings count for less, so it brings out clusters
      also in dense problems.
    - `"rcm"`: reverse Cuthill-McKee on which couplings are nonzero, ignoring
      their size. It packs the couplings into a narrow band around the
      diagonal, which shows the structure of sparse problems, such as lattices.

    Spins with no couplings between them form separate components. Each
    component is ordered on its own and the components follow each other, in
    the order of their lowest spin.

    Args:
        problem: The problem whose spins to order.
        method: `"spectral"` or `"rcm"`.

    Returns:
        A permutation of `0 ... n - 1`: position `k` holds the spin placed `k`-th.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}.")
    weights = np.abs(problem.j).astype(np.float64)
    graph = sp.csr_array(weights)
    if method == "rcm":
        return reverse_cuthill_mckee(graph, symmetric_mode=True).astype(DEFAULT_INDEX_DTYPE)

    _, labels = connected_components(graph, directed=False)
    pieces = [np.empty(0, dtype=np.intp)]
    for label in dict.fromkeys(labels):  # components in the order of their lowest spin
        members = np.flatnonzero(labels == label)
        pieces.append(members[_fiedler_order(weights[np.ix_(members, members)])])
    return np.concatenate(pieces).astype(DEFAULT_INDEX_DTYPE)


def _fiedler_order(weights: np.ndarray) -> np.ndarray:
    """The order of the Fiedler vector of one connected component, with its sign fixed."""
    if weights.shape[0] < 3:
        return np.arange(weights.shape[0])
    laplacian = np.diag(weights.sum(axis=1)) - weights
    fiedler = np.linalg.eigh(laplacian)[1][:, 1]
    if fiedler[np.argmax(np.abs(fiedler))] < 0.0:  # an eigenvector's sign is arbitrary: fix it
        fiedler = -fiedler
    return np.argsort(fiedler, kind="stable")
