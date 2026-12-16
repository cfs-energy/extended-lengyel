"""Steady states of the forward model, found as roots in target temperature.

The impurity fraction is known. A steady state is a target temperature at which the power balance
requires exactly that fraction. The model can have more than one (up to three have been seen): the
plain loop finds the hot one, and the default returns the coldest one the loop is attracted to.

The residual is the required fraction minus the supplied fraction. It is sampled from 0.01 to 2000 eV,
and every sign change is refined by bracketing. Two roots closer together than the sample spacing are not resolved.
"""

from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.optimize import brentq

from .inverse_root import PowerBalance, SteadyState
from .solver import ModelInputs, SolverResult, _iterate

# Target temperatures (eV) sampled for a sign change of the residual. Logarithmic below 5 eV and above 150 eV,
# linear between. The loop converges to roots up to several hundred eV, so the scan reaches 2000 eV.
_SCAN_GRID = np.concatenate(
    [np.geomspace(0.01, 0.05, 9)[:-1], np.geomspace(0.05, 5.0, 40), np.linspace(5.2, 150.0, 100), np.geomspace(150.0, 2000.0, 25)[1:]]
)
# Registered output slots; with more roots the coldest are kept and the true count is reported.
MAX_ROOT_BRANCHES = 4


def _refine_root(residual: Callable[[float], float], lo: float, hi: float) -> float | None:
    """The root of ``residual`` in the bracket, or None when brentq rejects it (a NaN inside the bracket)."""
    try:
        return brentq(residual, lo, hi, xtol=1e-10)
    except ValueError:
        return None


def find_forward_roots(p: ModelInputs) -> list[float]:
    """Target temperatures (eV, ascending) at which the supplied impurity fraction satisfies the power balance."""
    impurity_fraction = p.require("seed_impurity_concentration")

    def residual(target_electron_temp: float) -> float:
        return PowerBalance.at(p, target_electron_temp).residual(impurity_fraction)

    with np.errstate(all="ignore"):
        residual_on_grid = np.array([residual(temperature) for temperature in _SCAN_GRID])
        refined = (
            _refine_root(residual, _SCAN_GRID[i], _SCAN_GRID[i + 1])
            for i in range(len(_SCAN_GRID) - 1)
            if np.isfinite(residual_on_grid[i])
            and np.isfinite(residual_on_grid[i + 1])
            and residual_on_grid[i] * residual_on_grid[i + 1] < 0
        )
        return [root for root in refined if root is not None]


def coldest_attractor_root(p: ModelInputs) -> tuple[float | None, bool]:
    """The coldest root the relaxed loop is attracted to, and whether the scan found any root at all.

    An attractor is a root where the residual falls through zero as the target temperature rises, so the
    scan stops at the first change from positive to negative. The second return is true when any sign
    change was seen, including one that is not an attractor.
    """
    impurity_fraction = p.require("seed_impurity_concentration")

    def residual(target_electron_temp: float) -> float:
        return PowerBalance.at(p, target_electron_temp).residual(impurity_fraction)

    found_root = False
    with np.errstate(all="ignore"):
        residual_at_lower_temperature = residual(_SCAN_GRID[0])
        for lower_temperature, upper_temperature in pairwise(_SCAN_GRID):
            residual_at_upper_temperature = residual(upper_temperature)
            ends_are_finite = np.isfinite(residual_at_lower_temperature) and np.isfinite(residual_at_upper_temperature)
            if ends_are_finite and residual_at_lower_temperature * residual_at_upper_temperature < 0:
                found_root = True
                if residual_at_lower_temperature > 0 and (root := _refine_root(residual, lower_temperature, upper_temperature)) is not None:
                    return root, True
            residual_at_lower_temperature = residual_at_upper_temperature
    return None, found_root


def solve_forward_at_root(p: ModelInputs, target_electron_temp: float) -> SolverResult:
    """The forward loop warm-started at the steady state with target temperature ``target_electron_temp``, to assemble its outputs."""
    balance = PowerBalance.at(p, target_electron_temp)
    seed_impurity_concentration = p.require("seed_impurity_concentration")
    at_root = balance.required_c_or_raise(seed_impurity_concentration)
    state = at_root.state
    start = SteadyState(
        seed_impurity_concentration=seed_impurity_concentration,
        separatrix_electron_temp=at_root.separatrix_electron_temp,
        alpha_t=state["alpha_t"],
        divertor_z_effective=state["z_div"],
        separatrix_z_effective=state["z_sep"],
        target_electron_temp=target_electron_temp,
        divertor_entrance_electron_temp=at_root.divertor_entrance_electron_temp,
        q_parallel_at_cc_interface=at_root.q_parallel_at_cc_interface,
    )
    return _iterate(replace(p, target_electron_temp=None), "forward", False, warm_start=start)


def solve_forward_all_roots(p: ModelInputs) -> tuple[list[SolverResult], int]:
    """The coldest ``MAX_ROOT_BRANCHES`` steady states, each assembled by restarting the forward loop at its root, and the true root count."""
    roots = find_forward_roots(p)
    return [solve_forward_at_root(p, target_electron_temp) for target_electron_temp in roots[:MAX_ROOT_BRANCHES]], len(roots)


__all__ = [
    "MAX_ROOT_BRANCHES",
    "coldest_attractor_root",
    "find_forward_roots",
    "solve_forward_all_roots",
    "solve_forward_at_root",
]
