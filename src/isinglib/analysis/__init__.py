"""Analysis: inspect problems and their states, in numbers and pictures, without solving them.

Plotting needs the optional extra `isinglib[plot]`.
"""

from isinglib.analysis.fields import is_local_minimum, local_fields
from isinglib.analysis.ordering import coupling_order
from isinglib.analysis.plots import CouplingsPlot, plot_couplings

__all__ = ("CouplingsPlot", "coupling_order", "is_local_minimum", "local_fields", "plot_couplings")
