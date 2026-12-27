from __future__ import annotations

import builtins
from typing import Any

import numpy as np
import pytest

from isinglib import Problem
from isinglib.analysis import plot_couplings

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")


@pytest.fixture
def problem() -> Problem:
    j = np.array([[0.0, 2.0, 0.0], [2.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    return Problem(j, h=[0.0, 3.0, -0.5])


@pytest.fixture(autouse=True)
def _close_figures() -> Any:
    yield
    plt.close("all")


def test_draws_j_with_zeros_left_out_and_h_beside_it(problem: Problem) -> None:
    fig, ax = plt.subplots()
    art = plot_couplings(problem, ax=ax)
    j = np.ma.asarray(art.j.get_array())
    assert np.array_equal(j.data, problem.j)
    assert np.array_equal(np.ma.getmaskarray(j), problem.j == 0.0)
    assert art.h is not None and art.h_ax is not None
    h = np.ma.asarray(art.h.get_array()).ravel()
    assert np.array_equal(h.data, problem.h)
    assert np.ma.getmaskarray(h).tolist() == [True, False, False]
    assert art.h_ax.get_ylim() == ax.get_ylim()  # h_i level with row i
    fig.canvas.draw()


def test_one_scale_symmetric_around_zero_covers_j_and_h(problem: Problem) -> None:
    art = plot_couplings(problem, ax=plt.subplots()[1])
    assert art.h is not None
    assert art.j.get_clim() == art.h.get_clim() == (-3.0, 3.0)


def test_without_h_the_scale_follows_j_only(problem: Problem) -> None:
    art = plot_couplings(problem, ax=plt.subplots()[1], h=False)
    assert art.h is None and art.h_ax is None
    assert art.j.get_clim() == (-2.0, 2.0)


def test_keyword_arguments_reach_imshow(problem: Problem) -> None:
    art = plot_couplings(problem, ax=plt.subplots()[1], cmap="PuOr", vmin=-1.0, vmax=1.0)
    assert art.j.get_cmap().name.startswith("PuOr")
    assert art.j.get_clim() == (-1.0, 1.0)
    assert art.h is not None and art.h.get_clim() == (-1.0, 1.0)


def test_draws_into_the_current_axes_by_default(problem: Problem) -> None:
    _, ax = plt.subplots()
    assert plot_couplings(problem).j.axes is ax


def test_without_matplotlib_the_error_names_the_extra(problem: Problem, monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def no_matplotlib(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_matplotlib)
    with pytest.raises(ImportError, match=r"isinglib\[plot\]"):
        plot_couplings(problem)
