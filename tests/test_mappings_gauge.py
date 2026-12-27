from __future__ import annotations

import itertools

import numpy as np
import pytest

from isinglib import Problem
from isinglib.mappings import gauge

T = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0])


def test_every_state_keeps_the_energy_of_the_state_it_decodes_to(small_problem: Problem) -> None:
    p = small_problem.replace(c=2.5)
    gauged = gauge.encode(p, T)
    for s in itertools.product((-1.0, 1.0), repeat=p.n):
        assert gauged.energy(s) == pytest.approx(p.energy(gauge.decode(s, T)))


def test_the_reference_becomes_all_up() -> None:
    assert np.array_equal(gauge.decode(np.ones(6), T), T)


def test_signs_tell_which_couplings_the_reference_satisfies() -> None:
    p = Problem([[0, 3, -2], [3, 0, 1], [-2, 1, 0]])
    gauged = gauge.encode(p, [1, 1, -1])
    assert np.array_equal(gauged.j, [[0, 3, 2], [3, 0, -1], [2, -1, 0]])


def test_encoding_twice_gives_the_problem_back(small_problem: Problem) -> None:
    assert gauge.encode(gauge.encode(small_problem, T), T) == small_problem


def test_encode_keeps_the_dtype(small_problem: Problem) -> None:
    assert gauge.encode(small_problem.astype(np.float32), T).dtype == np.float32


def test_rejects_mismatched_or_invalid_references(small_problem: Problem) -> None:
    with pytest.raises(ValueError, match="shape"):
        gauge.encode(small_problem, T[:-1])
    with pytest.raises(ValueError, match="shape"):
        gauge.decode(np.ones(5), T)
    with pytest.raises(ValueError, match="only"):
        gauge.encode(small_problem, np.zeros(6))
