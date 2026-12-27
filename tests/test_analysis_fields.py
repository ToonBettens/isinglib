from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import pytest

from isinglib import Problem, generators
from isinglib.analysis import is_local_minimum, local_fields
from isinglib.solvers import local_search
from isinglib.topology import complete, path


def _flipped(s: np.ndarray, i: int) -> np.ndarray:
    out = s.copy()
    out[i] = -out[i]
    return out


def test_fields_give_the_energy_change_of_every_flip(small_problem: Problem) -> None:
    s = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0])
    change = [small_problem.energy(_flipped(s, i)) - small_problem.energy(s) for i in range(small_problem.n)]
    assert 2.0 * s * local_fields(small_problem, s) == pytest.approx(change)


def test_local_minimum_matches_trying_every_flip(small_problem: Problem) -> None:
    p = small_problem
    verdicts = []
    for bits in itertools.product((-1.0, 1.0), repeat=p.n):
        s = np.array(bits)
        verdicts.append(is_local_minimum(p, s))
        assert verdicts[-1] == all(p.energy(_flipped(s, i)) >= p.energy(s) for i in range(p.n))
    assert any(verdicts) and not all(verdicts)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_descent_ends_in_a_local_minimum(make_problem: Callable[..., Problem], dtype: type) -> None:
    p = make_problem(40).astype(dtype)
    assert is_local_minimum(p, local_search(p, rng=0).spins)


def test_a_zero_field_does_not_break_a_local_minimum() -> None:
    p = generators.constant(path(4), 1.0)
    assert is_local_minimum(p, [1, 1, -1, -1])  # a domain wall moves for free
    assert not is_local_minimum(p, [1, 1, 1, -1])


def test_a_field_of_rounding_error_counts_as_zero() -> None:
    j = np.zeros((4, 4))
    j[0, 1:] = j[1:, 0] = [0.1, 0.2, -0.3]
    p = Problem(j)
    s = np.array([-1.0, 1.0, 1.0, 1.0])
    assert local_fields(p, s)[0] != 0.0
    p = p.replace(h=[0.0, 1.0, 1.0, 1.0])  # hold the others in place
    assert is_local_minimum(p, s) and is_local_minimum(p, _flipped(s, 0))


def test_a_small_real_field_is_not_ignored() -> None:
    p = generators.constant(complete(3), 0.0).replace(h=[1e-9, 1.0, 1e6])
    assert not is_local_minimum(p, [-1, 1, 1])


def test_fields_keep_the_dtype(small_problem: Problem) -> None:
    assert local_fields(small_problem.astype(np.float32), np.ones(6)).dtype == np.float32


@pytest.mark.parametrize("function", [local_fields, is_local_minimum])
def test_rejects_a_state_that_is_not_spins(function: Callable[..., object], small_problem: Problem) -> None:
    with pytest.raises(ValueError, match="shape"):
        function(small_problem, np.ones(5))
    with pytest.raises(ValueError, match="only"):
        function(small_problem, np.zeros(6))
