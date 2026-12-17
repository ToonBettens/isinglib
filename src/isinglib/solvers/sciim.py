from __future__ import annotations

import heapq
import time

import numpy as np
import numpy.typing as npt

from isinglib._evaluate import effective_field, energy
from isinglib.dtypes import DEFAULT_INDEX_DTYPE
from isinglib.problem import Problem
from isinglib.solvers.base import Solution
from isinglib.states import random_spins

__all__ = ("sciim",)

_TIME_RTOL = 1e-12  # crossings closer than this, relative to the time, are simultaneous


def sciim(
    problem: Problem,
    *,
    initial: npt.ArrayLike | None = None,
    t_max: float | None = None,
    rng: np.random.Generator | int | None = None,
) -> Solution:
    """Sign-coupled integrator Ising machine (SCIIM), simulated event by event.

    Each spin has a continuous state `x_i` that integrates a field computed
    from the signs of the others,

        dx_i/dt = F_i = sum_j j_ij sgn(x_j) + h_i,

    and stops at -1 or +1. The spin is the sign of `x_i`.

    Between sign changes every field is constant, so every `x_i` moves in a
    straight line and the only events are the zero crossings. The simulation
    jumps from one crossing to the next, so it is exact and has no time step.
    A crossing flips that spin, which changes its neighbours' fields and so
    their slopes. The flipped spin starts again from `x_i = 0`.

    A spin heads for zero only while its field opposes its sign, so every flip
    lowers the energy, by `2 |F_i|`, and the machine comes to rest in a
    single-flip local minimum. The next spin to flip is the one whose crossing
    is soonest, `|x_i| / |F_i|` away. With every `x_i` at -1 or +1 that is the
    steepest flip; otherwise spins already on their way can go first.

    Crossings within a relative `1e-12` of each other count as simultaneous and
    are taken in random order.

    Args:
        problem: The problem to solve.
        initial: Starting states `x_i` in `[-1, 1]`, none exactly 0. Spins are
            accepted as they are and start at -1 or +1. A random state of
            spins is drawn if not given.
        t_max: Time at which to stop. If not given, run until no spin is left
            to flip.
        rng: Random generator or seed.

    Returns:
        A `Solution` with:
        - `problem_id`: fingerprint of `problem`.
        - `solver`: `"sciim"`.
        - `spins`: the signs at the end.
        - `energy`: their energy.
        - `elapsed_s`: wall-clock time the solve took, in seconds.
        - `flips`: spin index of each flip, in order.
        - `flip_times`: time of each flip, same length as `flips`.
        - `energy_trace`: energy after each flip, same length as `flips`.
        - `x`: the states `x_i` at the end.
        - `t_end`: `t_max` if given, else the time of the last flip.
        - `converged`: whether no spin was left to flip at the end.
    """
    t0 = time.perf_counter()
    _rng = np.random.default_rng(rng)
    j, h, c, n = problem.j, problem.h, problem.c, problem.n

    if initial is None:
        x = random_spins(n, rng=_rng).astype(float)
    else:
        x = np.array(initial, dtype=float)
        if x.shape != (n,):
            raise ValueError(f"initial must have shape ({n},), got {x.shape}.")
        if np.any(np.abs(x) > 1.0):
            raise ValueError("initial must lie in [-1, 1].")
        if np.any(x == 0.0):
            raise ValueError("initial must not be exactly 0: every spin needs a sign.")
    if t_max is not None and t_max < 0.0:
        raise ValueError(f"t_max must be non-negative, got {t_max}.")

    s = np.sign(x)
    neighbours = [np.flatnonzero(j[:, k]) for k in range(n)]
    field = effective_field(j, h, s)
    curr_energy = energy(j, h, c, s, h_eff=field)
    stamp = np.zeros(n)  # time at which each x was last brought up to date
    version = np.zeros(n, dtype=np.int64)  # queue entries of an older version are stale
    queue: list[tuple[float, int, int]] = []  # (crossing time, spin, version)

    def schedule(i: int, t: float) -> None:
        if field[i] * s[i] < 0.0:
            heapq.heappush(queue, (t + abs(x[i]) / abs(field[i]), i, int(version[i])))

    for i in range(n):
        schedule(i, 0.0)

    flips: list[int] = []
    flip_times: list[float] = []
    energy_trace: list[float] = []

    while queue:
        if t_max is not None and queue[0][0] > t_max:
            break
        t, k, token = heapq.heappop(queue)
        if token != version[k]:
            continue
        ties = [(t, k, token)]
        while queue and queue[0][0] <= t + _TIME_RTOL * max(t, 1.0):
            entry = heapq.heappop(queue)
            if entry[2] == version[entry[1]]:
                ties.append(entry)
        if len(ties) > 1:
            _, k, _ = ties.pop(int(_rng.integers(len(ties))))
            for entry in ties:
                heapq.heappush(queue, entry)

        x[k], stamp[k] = 0.0, t
        curr_energy += 2.0 * s[k] * field[k]
        s[k] = -s[k]
        flips.append(k)
        flip_times.append(t)
        energy_trace.append(curr_energy)

        nb = neighbours[k]
        x[nb] = np.clip(x[nb] + field[nb] * (t - stamp[nb]), -1.0, 1.0)
        stamp[nb] = t
        field[nb] += 2.0 * j[nb, k] * s[k]
        version[k] += 1
        version[nb] += 1
        for i in nb:
            schedule(int(i), t)

    converged = not any(token == version[i] for _, i, token in queue)
    t_end = t_max if t_max is not None else (flip_times[-1] if flips else 0.0)
    x = np.clip(x + field * (t_end - stamp), -1.0, 1.0)

    return Solution(
        problem_id=problem.fingerprint,
        solver="sciim",
        spins=s.astype(problem.dtype),
        energy=float(curr_energy),
        elapsed_s=time.perf_counter() - t0,
        flips=np.array(flips, dtype=DEFAULT_INDEX_DTYPE),
        flip_times=np.array(flip_times),
        energy_trace=np.array(energy_trace, dtype=problem.dtype),
        x=x,
        t_end=t_end,
        converged=converged,
    )
