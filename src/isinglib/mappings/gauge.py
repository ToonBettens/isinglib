from __future__ import annotations

import numpy as np
import numpy.typing as npt

from isinglib.dtypes import FloatArray
from isinglib.problem import Problem
from isinglib.states import ensure_spins

__all__ = ("decode", "encode")


def encode(problem: Problem, reference: npt.ArrayLike) -> Problem:
    """Redefine "up" for every spin as its direction in the state `reference`.

    With `t` the reference, `j'[i, k] = t_i t_k j[i, k]` and `h'[i] = t_i h[i]`, so
    `E'(s) = E(t s)`: only signs change, and every state keeps the energy of the state
    it decodes to. The reference itself becomes the state with all spins up.

    In the result, the sign of a coupling or field says whether the reference
    satisfies it: positive if it does, negative if it does not. Gauged to a ground
    state, the negative entries are the problem's frustration.

    Args:
        problem: The problem to rewrite.
        reference: (n,) spin vector, valued in {-1, +1}.
    """
    t = ensure_spins(reference, problem.n, dtype=problem.dtype)
    return problem.replace(j=t[:, None] * problem.j * t, h=t * problem.h)


def decode(spins: npt.ArrayLike, reference: npt.ArrayLike) -> FloatArray:
    """Decode a state of the gauged problem to the original spins: `t * s`.

    Args:
        spins: (n,) spin vector of the gauged problem.
        reference: The reference given to `encode`.
    """
    t = ensure_spins(reference, np.size(reference))
    return t * ensure_spins(spins, t.size)
