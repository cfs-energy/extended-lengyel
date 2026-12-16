"""Steady-state 1D detachment models.

A cfspopcon plugin. Importing this package registers nothing; call
``cfspopcon.register_plugin("extended_lengyel")`` or list ``extended_lengyel``
in an input file's ``plugins`` section.
"""

from .config import read_config

from . import atomic_data
from . import initialize, postprocess
from . import kallenbach_model
from . import cc_fits
from . import spatial_lengyel_model
from . import iterative_solver

__all__ = [
    "atomic_data",
    "cc_fits",
    "initialize",
    "iterative_solver",
    "kallenbach_model",
    "postprocess",
    "read_config",
    "spatial_lengyel_model",
]
