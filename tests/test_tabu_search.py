from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from isinglib import Problem, generators
from isinglib.solvers import tabu_search
from isinglib.topology import complete


@pytest.mark.parametrize("tenure", [1, 2, 3, 10])
def test_a_flipped_spin_stays_tabu_for_tabu_tenure_steps(make_problem: Callable[..., Problem], tenure: int) -> None:
    """A spin flipped again within `tenure` steps must have reached a new best: the aspiration."""
    problem = make_problem(30, seed=1)
    sol = tabu_search(problem, n_steps=300, tabu_tenure=tenure, rng=0, keep_flips=True, keep_energy_trace=True)
    last_flip: dict[int, int] = {}
    best = np.inf  # the start's energy is not reported, so this only lets more through
    for step, (k, e) in enumerate(zip(sol.flips.tolist(), sol.energy_trace, strict=True)):
        if k in last_flip and step - last_flip[k] <= tenure:
            assert e < best, f"spin {k} flipped at step {last_flip[k]} and again at {step}"
        last_flip[k] = step
        best = min(best, e)


def test_tenure_one_prevents_flipping_straight_back(make_problem: Callable[..., Problem]) -> None:
    problem = make_problem(30, seed=2)
    flips = tabu_search(problem, n_steps=300, tabu_tenure=1, rng=0, keep_flips=True).flips
    assert len(flips) == 300
    assert np.all(flips[1:] != flips[:-1])


def test_equally_good_flips_are_picked_at_random() -> None:
    problem = generators.constant(complete(8), 1.0)
    start = [1, 1, 1, 1, -1, -1, -1, -1]  # every flip is equally good
    first = {int(tabu_search(problem, initial=start, n_steps=1, rng=r, keep_flips=True).flips[0]) for r in range(100)}
    assert first == set(range(8))


def test_does_not_cycle_on_a_lattice_with_many_ties() -> None:
    problem = generators.edwards_anderson(6, rng=0)
    energies = [tabu_search(problem, n_steps=5_000, rng=r).energy for r in range(3)]
    assert max(energies) <= -374.0  # the best found by any solver is -378; a cycling search ends at -330 to -354


@pytest.mark.parametrize("n", [2, 3, 8, 30])
def test_the_default_tenure_never_blocks_every_spin(make_problem: Callable[..., Problem], n: int) -> None:
    assert tabu_search(make_problem(n), n_steps=200, rng=0).steps_taken == 200


def test_rejects_a_tenure_below_one(small_problem: Problem) -> None:
    with pytest.raises(ValueError, match="tabu_tenure"):
        tabu_search(small_problem, tabu_tenure=0)
