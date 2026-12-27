from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from isinglib.problem import Problem

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.image import AxesImage

__all__ = ("CouplingsPlot", "plot_couplings")

_STRIP_WIDTH = 0.05  # width of the h strip, as a share of the matrix's width
_STRIP_GAP = 0.02  # gap between the h strip and the matrix, same unit


class CouplingsPlot(NamedTuple):
    """What `plot_couplings` drew."""

    j: AxesImage
    """The image of `j`. Hand it to `Figure.colorbar`: its scale holds for `h` too."""
    h: AxesImage | None
    """The image of `h`, or None if `h` was not drawn."""
    h_ax: Axes | None
    """The axes holding the `h` strip, or None if `h` was not drawn."""


def plot_couplings(problem: Problem, *, ax: Axes | None = None, h: bool = True, **kwargs: Any) -> CouplingsPlot:
    """Draw the coupling matrix as a grid of coloured cells, with the fields beside it.

    Cell `(i, k)` shows `j_ik`. The colours run from negative to positive,
    centred on 0, and zero couplings are left white, so the picture shows at a
    glance how dense the problem is and which signs dominate. Clusters show up
    as blocks on the diagonal once the spins are ordered to bring them out:
    see `coupling_order` and `Problem.permute`.

    The fields `h` are drawn as a one-column strip left of the matrix, with
    `h_i` level with row `i`, on the same colour scale as `j`. Zero fields are
    left white too.

    Only draws: showing, saving and the figure's layout are left to the caller.

    Args:
        problem: The problem to draw.
        ax: The axes to draw `j` in. The current axes if not given.
        h: Whether to draw the strip of fields.
        **kwargs: Passed to `Axes.imshow` for both `j` and `h`, e.g. `cmap`,
            `vmin` and `vmax`, or `norm`. By default the colormap is `"RdBu_r"`
            and the scale is symmetric around 0, up to the largest `|j_ik|` or
            `|h_i|`. Zero couplings stay white whatever the colormap.

    Returns:
        A `CouplingsPlot` holding the image of `j`, and the image and axes of the
        `h` strip.
    """
    plt, colormaps = _import_matplotlib()
    if ax is None:
        ax = plt.gca()

    kwargs.setdefault("interpolation", "nearest")
    cmap = kwargs.pop("cmap", "RdBu_r")
    kwargs["cmap"] = (colormaps[cmap] if isinstance(cmap, str) else cmap).with_extremes(bad="white")
    if "norm" not in kwargs:
        limit = float(np.max(np.abs(problem.j), initial=0.0))
        if h:
            limit = max(limit, float(np.max(np.abs(problem.h), initial=0.0)))
        limit = limit or 1.0
        kwargs.setdefault("vmin", -limit)
        kwargs.setdefault("vmax", limit)

    j_image = ax.imshow(np.ma.masked_equal(problem.j, 0.0), **kwargs)
    if not h:
        return CouplingsPlot(j_image, None, None)

    h_ax = ax.inset_axes((-_STRIP_GAP - _STRIP_WIDTH, 0.0, _STRIP_WIDTH, 1.0), sharey=ax)
    n = problem.n
    strip: dict[str, Any] = {
        **kwargs,
        "aspect": "auto",
        "extent": (-0.5, 0.5, n - 0.5, -0.5),
    }  # one column, as tall as `j`
    h_image = h_ax.imshow(np.ma.masked_equal(problem.h[:, None], 0.0), **strip)
    h_ax.set_xticks([0.0], ["h"])
    ax.tick_params(labelleft=False)
    return CouplingsPlot(j_image, h_image, h_ax)


def _import_matplotlib() -> tuple[Any, Any]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib import colormaps
    except ImportError as e:
        raise ImportError(
            "Plotting needs matplotlib, which is an optional dependency. Install it with: pip install 'isinglib[plot]'"
        ) from e
    return plt, colormaps
