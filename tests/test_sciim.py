from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from isinglib import Problem
from isinglib.solvers import sciim


def decoupled(n: int) -> Problem:
    """No couplings, fields 1 ... n: from all -1, spin i heads for zero at slope i + 1."""
    return Problem(np.zeros((n, n)), h=np.arange(1.0, n + 1))


def test_every_flip_lowers_the_energy_and_the_machine_rests_in_a_local_minimum(
    make_problem: Callable[..., Problem],
) -> None:
    problem = make_problem(30, seed=3)
    initial = np.random.default_rng(3).uniform(-1.0, 1.0, 30)
    sol = sciim(problem, initial=initial, rng=0)
    assert sol.converged
    assert len(sol.flips) > 0
    s = np.sign(initial)
    energies = [problem.energy(s)]
    for k in sol.flips:
        s[k] = -s[k]
        energies.append(problem.energy(s))
    assert np.allclose(energies[1:], sol.energy_trace)
    assert np.all(np.diff(energies) < 0.0)
    assert np.all(np.diff(sol.flip_times) >= 0.0)
    assert sol.t_end == sol.flip_times[-1]
    assert np.all(sol.spins * (problem.j @ sol.spins + problem.h) >= 0.0)
    assert sol.x[sol.flips[-1]] == 0.0  # the last flip has just happened
    moved = sol.x != 0.0
    assert np.array_equal(np.sign(sol.x[moved]), sol.spins[moved])


def test_crossings_are_exact() -> None:
    problem = decoupled(5)
    sol = sciim(problem, initial=-np.ones(5))
    assert np.array_equal(sol.flips, [4, 3, 2, 1, 0])
    assert np.allclose(sol.flip_times, 1.0 / np.array([5.0, 4.0, 3.0, 2.0, 1.0]))
    # after its flip, spin i rises from 0 at slope i + 1 until the last flip at t = 1
    assert np.allclose(sol.x, np.minimum(1.0, np.arange(1.0, 6.0) * (1.0 - sol.flip_times[::-1])))


def test_from_plus_or_minus_one_the_first_flip_is_the_steepest(make_problem: Callable[..., Problem]) -> None:
    problem = make_problem(30, seed=4)
    initial = np.where(np.random.default_rng(4).random(30) < 0.5, 1.0, -1.0)
    sol = sciim(problem, initial=initial, rng=0)
    gain = -2.0 * initial * (problem.j @ initial + problem.h)  # energy drop of each flip
    assert sol.flips[0] == np.argmax(gain)
    assert sol.flip_times[0] == pytest.approx(2.0 / gain.max())


def test_a_partly_travelled_spin_overtakes_a_steeper_one() -> None:
    problem = Problem(np.zeros((2, 2)), h=np.array([1.0, 4.0]))
    sol = sciim(problem, initial=[-0.1, -1.0])
    assert np.array_equal(sol.flips, [0, 1])
    assert np.allclose(sol.flip_times, [0.1, 0.25])


def test_t_max_stops_early_and_reports_the_state_at_t_max() -> None:
    problem = decoupled(5)
    sol = sciim(problem, initial=-np.ones(5), t_max=0.3)
    assert not sol.converged
    assert sol.t_end == 0.3
    assert np.array_equal(sol.flips, [4, 3])
    # spins 0-2 still rising from -1; spins 3 and 4 flipped at 1/4 and 1/5
    assert np.allclose(sol.x, [-0.7, -0.4, -0.1, 4.0 * 0.05, 5.0 * 0.1])


def test_a_local_minimum_does_not_move(make_problem: Callable[..., Problem]) -> None:
    problem = make_problem(20, seed=5)
    rest = sciim(problem, rng=0).spins
    sol = sciim(problem, initial=rest)
    assert len(sol.flips) == 0
    assert sol.converged
    assert sol.t_end == 0.0


def test_simultaneous_crossings_are_taken_in_random_order() -> None:
    problem = Problem(-(np.ones((3, 3)) - np.eye(3)))  # each pair wants opposite signs
    firsts = {int(sciim(problem, initial=np.ones(3), rng=seed).flips[0]) for seed in range(30)}
    assert firsts == {0, 1, 2}


@pytest.mark.parametrize(
    ("initial", "message"),
    [([0.5, 0.5], "shape"), ([0.5, 1.5, -0.5], r"\[-1, 1\]"), ([0.5, 0.0, -0.5], "exactly 0")],
)
def test_invalid_initial_states_are_rejected(initial: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        sciim(decoupled(3), initial=initial)


def test_negative_t_max_is_rejected() -> None:
    with pytest.raises(ValueError, match="t_max"):
        sciim(decoupled(3), t_max=-1.0)
