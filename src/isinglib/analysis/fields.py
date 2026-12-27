from __future__ import annotations

import numpy as np
import numpy.typing as npt

from isinglib._evaluate import effective_field
from isinglib.dtypes import FloatArray
from isinglib.problem import Problem
from isinglib.states import ensure_spins

__all__ = ("is_local_minimum", "local_fields")

_RTOL = 1e-12  # a field below this share of the weights it sums is rounding error


def local_fields(problem: Problem, spins: npt.ArrayLike) -> FloatArray:
    """The field on every spin, `F = j s + h`.

    A spin that agrees with its field (`s_i F_i > 0`) is satisfied. Flipping spin `i`
    alone changes the energy by `2 s_i F_i`, so it helps only where `s_i F_i < 0`.

    Args:
        problem: The problem the state belongs to.
        spins: (n,) spin vector, valued in {-1, +1}.
    """
    return effective_field(problem.j, problem.h, ensure_spins(spins, problem.n, dtype=problem.dtype))


def is_local_minimum(problem: Problem, spins: npt.ArrayLike) -> bool:
    """Whether no single spin flip lowers the energy.

    Flips that leave the energy unchanged (a field of zero) are allowed, so a state on
    a plateau counts, even if a lower state is reachable by first moving along it.
    A field within rounding error of zero, relative to the couplings and field that
    add up to it, is taken as zero.

    Args:
        problem: The problem the state belongs to.
        spins: (n,) spin vector, valued in {-1, +1}.
    """
    p = problem.astype(np.float64)
    s = ensure_spins(spins, p.n)
    weights = np.abs(p.j).sum(axis=1) + np.abs(p.h)
    return bool(np.all(s * local_fields(p, s) >= -_RTOL * weights))
