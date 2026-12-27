from __future__ import annotations

import itertools

import numpy as np
import pytest

from isinglib import Problem, generators
from isinglib.mappings.quantization import lsb_min_error, quantize
from isinglib.topology import complete


def _problem(n: int = 8, seed: int = 0, h_scale: float = 1.0) -> Problem:
    h = np.random.default_rng(seed + 1).normal(0.0, h_scale, n)
    return generators.gaussian(complete(n), rng=seed).replace(h=h, c=2.5)


def _star(j: list[float], h: list[float] | float = 0.0) -> Problem:
    """A star whose couplings are `j`."""
    n = len(j) + 1
    m = np.zeros((n, n))
    m[0, 1:] = m[1:, 0] = j
    return Problem(m, h)


def _error(p: Problem, q: Problem) -> float:
    return float(((p.j - q.j) ** 2).sum() / 2 + ((p.h - q.h) ** 2).sum())


def test_values_become_integer_codes_within_range() -> None:
    p = _problem()
    lsb = max(np.abs(p.j).max(), np.abs(p.h).max()) / 7
    q = quantize(p, 4)
    for before, after in ((p.j, q.j), (p.h, q.h)):
        codes = after / lsb
        assert np.allclose(codes, np.rint(codes))
        assert np.abs(codes).max() <= 7 + 1e-9
        assert np.abs(after - before).max() <= lsb / 2 + 1e-12
    assert q.c == p.c


def test_given_lsb_rounds_and_clips() -> None:
    q = quantize(_star([0.4, -1.6, 20.0]), 4, lsb=1.0)
    assert np.array_equal(q.j[0], [0.0, 0.0, -2.0, 7.0])


def test_large_fields_drown_the_couplings_unless_they_get_more_bits() -> None:
    p = _star([1.0, -1.0], h=[20.0, 0.0, 0.0])
    assert np.all(quantize(p, 4).j == 0.0)
    q = quantize(p, 4, h_bits=9)
    assert np.allclose(q.j, p.j)
    assert np.allclose(q.h, p.h, atol=1 / 14)


@pytest.mark.parametrize("bits", [2, 4, 6])
@pytest.mark.parametrize("h_scale", [0.0, 1.0, 10.0])
def test_lsb_min_error_beats_a_fine_scan(bits: int, h_scale: float) -> None:
    p = _problem(h_scale=h_scale)
    found = _error(p, quantize(p, bits, lsb=lsb_min_error(p, bits)))
    top = max(np.abs(p.j).max(), np.abs(p.h).max())
    scan = min(_error(p, quantize(p, bits, lsb=top / m)) for m in np.linspace(0.6, 2.0 ** (bits + 2), 4000))
    assert found <= scan * 1.01


def test_lsb_min_error_keeps_small_integers_exact() -> None:
    p = _star([1.0, -2.0, 5.0], h=[3.0, 0.0, 0.0, -1.0])
    assert quantize(p, 4) != p
    assert lsb_min_error(p, 4) == pytest.approx(1.0)
    assert quantize(p, 4, lsb=1.0) == p


def test_squared_error_is_the_mean_squared_energy_error_over_all_states() -> None:
    p = _problem(6)
    q = quantize(p, 3)
    states = itertools.product((-1.0, 1.0), repeat=p.n)
    assert np.mean([(p.energy(s) - q.energy(s)) ** 2 for s in states]) == pytest.approx(_error(p, q))


def test_a_zero_problem_stays_zero() -> None:
    p = Problem(np.zeros((3, 3)))
    assert quantize(p, 4) == p
    assert quantize(p, 4, lsb=lsb_min_error(p, 4)) == p


def test_keeps_the_dtype() -> None:
    p = _problem().astype(np.float32)
    assert quantize(p, 4).dtype == np.float32
    assert quantize(p, 4, lsb=lsb_min_error(p, 4)).dtype == np.float32


def test_rejects_bad_arguments() -> None:
    p = _problem()
    with pytest.raises(ValueError, match=r"^bits"):
        quantize(p, 1)
    with pytest.raises(ValueError, match="h_bits"):
        lsb_min_error(p, 4, h_bits=1)
    for lsb in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="lsb"):
            quantize(p, 4, lsb=lsb)
