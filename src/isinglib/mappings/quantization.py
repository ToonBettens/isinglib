from __future__ import annotations

import itertools

import numpy as np

from isinglib.problem import Problem

__all__ = ("lsb_min_error", "quantize")


def quantize(problem: Problem, bits: int, *, h_bits: int | None = None, lsb: float | None = None) -> Problem:
    """Round `j` and `h` to signed integer multiples of one common step, the LSB.

    Every value becomes `lsb * clip(round(value / lsb), -L, L)` with `L = 2**(bits - 1) - 1`,
    so 4 bits give the codes `-7 ... 7`. The result keeps the units of `problem`, its
    spins and its `c`. Divide by the LSB to get the integer codes.

    By default the LSB is the smallest one at which nothing clips. That has two pitfalls:

    - Fields much larger than the couplings set the LSB, and can round every
      coupling to zero. More `h_bits`, or a smaller `lsb` that clips, avoids this.
    - Values that already are small integers need not stay exact, as the largest one
      is stretched to the code `L`. Pass their own step as `lsb`, or use `lsb_min_error`.

    Args:
        problem: The problem to quantize.
        bits: Bits per coupling, sign included; at least 2.
        h_bits: Bits per field, sign included (default `bits`). More bits extend the
            range of the fields; the LSB stays the same as for the couplings.
        lsb: The step, in the units of `problem`. Values beyond `L * lsb` are clipped.
    """
    j_max, h_max = _max_codes(bits, h_bits)
    if lsb is None:
        lsb = max(_largest(problem.j) / j_max, _largest(problem.h) / h_max)
        if lsb == 0.0:  # nothing to round
            return problem
    elif not (np.isfinite(lsb) and lsb > 0.0):
        raise ValueError(f"lsb must be positive and finite, got {lsb}.")
    return problem.replace(j=lsb * _codes(problem.j, lsb, j_max), h=lsb * _codes(problem.h, lsb, h_max))


def lsb_min_error(problem: Problem, bits: int, *, h_bits: int | None = None) -> float:
    """The LSB for `quantize` with the smallest squared error `Σ_{i<j} Δj_ij² + Σ_i Δh_i²`.

    That sum is the mean squared energy error over all states. The LSB may clip the
    largest values to resolve the others better. It does not promise the best ground state.

    A search over candidate steps, each refined by least squares; the number of
    candidates grows as `2**bits`.

    Args:
        problem: The problem to quantize.
        bits: Bits per coupling, sign included; at least 2.
        h_bits: Bits per field, sign included (default `bits`).
    """
    j_max, h_max = _max_codes(bits, h_bits)
    couplings, j_counts = np.unique(np.abs(problem.j[np.triu_indices(problem.n, k=1)]), return_counts=True)
    fields, h_counts = np.unique(np.abs(problem.h), return_counts=True)
    values = np.concatenate([couplings, fields]).astype(np.float64)
    counts = np.concatenate([j_counts, h_counts])
    limits = np.repeat([j_max, h_max], [couplings.size, fields.size])

    top = _largest(values)
    if top == 0.0:
        return 1.0  # nothing to round: any step will do
    values /= top

    best_lsb, best_error = 1.0, np.inf
    for quarter in itertools.count(4):  # the largest value lands on code 1, 1.25, 1.5, ...
        step = 4.0 / quarter
        clipping = counts @ np.maximum(values - limits * step, 0.0) ** 2
        if clipping >= best_error:  # clipping only gets worse for smaller steps
            return best_lsb * top
        codes = _codes(values, step, limits)
        refined = float((counts * values) @ codes / (counts @ codes**2))
        error = counts @ (values - refined * codes) ** 2
        if error < best_error:
            best_lsb, best_error = refined, error
    raise AssertionError("unreachable")


def _max_codes(bits: int, h_bits: int | None) -> tuple[int, int]:
    """The largest code of a coupling and of a field."""
    h_bits = bits if h_bits is None else h_bits
    for name, value in (("bits", bits), ("h_bits", h_bits)):
        if value < 2:
            raise ValueError(f"{name} must be at least 2 (a sign and a magnitude), got {value}.")
    return 2 ** (bits - 1) - 1, 2 ** (h_bits - 1) - 1


def _largest(values: np.ndarray) -> float:
    return float(np.max(np.abs(values), initial=0.0))


def _codes(values: np.ndarray, lsb: float, limit: int | np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values.astype(np.float64) / lsb), -limit, limit)
