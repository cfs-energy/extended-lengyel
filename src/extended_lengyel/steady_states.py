"""Steady states of the forward model, and the density boundaries of the seeded bifurcation diagram.

At fixed inputs the inverse model gives the seed fraction ``c_z(T_t)`` that holds a steady state at target temperature
``T_t``; the forward roots at seed fraction ``c`` are where ``c_z(T_t) = c``. Extra roots therefore appear at extrema of
``c_z(T_t)``, so both boundaries follow from the power balance without scanning forward roots.

Public functions take densities in m^-3 and temperatures in eV; ``ModelInputs`` keeps its density in n20.
"""

from dataclasses import dataclass, replace

import numpy as np
import xarray as xr
from cfspopcon.unit_handling import magnitude_in_units, ureg
from scipy.optimize import brentq, minimize_scalar

from .iterative_solver.constants import n20_to_m3
from .iterative_solver.forward_roots import find_forward_roots
from .iterative_solver.inverse_root import PowerBalance, SteadyState, solve_inverse_steady_state_at_target
from .iterative_solver.solver import ModelInputs, is_attractor
from .iterative_solver.units import COMMON_TAIL_DEFAULTS, COMMON_TAIL_INPUT_UNITS

# Window searched for the peak seed fraction above the cold target temperature.
PEAK_SEARCH_MAX_TEMP = 300.0  # eV
PEAK_SEARCH_POINTS = 16


def model_inputs_from_dataset(ds: xr.Dataset) -> ModelInputs:
    """Build ModelInputs for the fixed-density inverse model from a case dataset, filling inputs it leaves out with the wrapper defaults.

    Raises ``KeyError`` for a required input (one without a default) that the dataset lacks.
    """
    units = {
        **COMMON_TAIL_INPUT_UNITS,
        "power_crossing_separatrix": ureg.MW,
        "separatrix_electron_density": ureg.m**-3,
        "target_electron_temp": ureg.eV,
    }
    kwargs = {}
    for key, unit in units.items():
        if key == "raise_on_failure":
            continue
        value = ds[key].item() if key in ds else COMMON_TAIL_DEFAULTS[key]
        kwargs[key] = value if unit is None or value is None else float(magnitude_in_units(value, unit))
    return ModelInputs.from_wrapper_args(**kwargs)


@dataclass(frozen=True)
class SteadyStateRoots:
    """Target temperatures (eV) of the cold and hot attractors and the unstable root between them; NaN where absent."""

    cold: float
    hot: float
    unstable: float


@dataclass(frozen=True)
class MultipleRootsBoundary:
    """Where the hot and unstable roots merge and vanish."""

    separatrix_electron_density: float  # m^-3
    target_electron_temp: float  # eV
    seed_impurity_concentration: float


def classify_roots_by_stability(temperatures: np.ndarray, is_attractor_flags: np.ndarray) -> SteadyStateRoots:
    """Split forward roots into cold, hot and unstable by whether each is an attractor.

    The coldest attractor is cold and the hottest (when there are two) is hot; the coldest repeller is the unstable basin edge.
    """
    temperatures, is_attractor_flags = np.asarray(temperatures, dtype=float), np.asarray(is_attractor_flags, dtype=bool)
    valid = np.isfinite(temperatures)
    attractors = np.sort(temperatures[valid & is_attractor_flags])
    repellers = np.sort(temperatures[valid & ~is_attractor_flags])
    return SteadyStateRoots(
        cold=float(attractors[0]) if attractors.size else np.nan,
        hot=float(attractors[-1]) if attractors.size > 1 else np.nan,
        unstable=float(repellers[0]) if repellers.size else np.nan,
    )


def find_steady_state_roots(
    inputs: ModelInputs, separatrix_electron_density: float, seed_impurity_concentration: float
) -> SteadyStateRoots:
    """Find every forward steady state at this density (m^-3) and seed fraction, classified by stability."""
    inputs = replace(
        inputs,
        separatrix_electron_density=separatrix_electron_density / n20_to_m3,
        seed_impurity_concentration=seed_impurity_concentration,
    )
    roots = find_forward_roots(inputs)
    return classify_roots_by_stability(np.array(roots), np.array([is_attractor(inputs, root) for root in roots], dtype=bool))


def bracket_inverse_seed_fraction(inputs: ModelInputs, separatrix_electron_density: float, target_electron_temp: float) -> float:
    """Solve for the inverse-model seed fraction at this density (m^-3) and target temperature (eV); NaN when none is positive.

    Brackets the root of ``c_req(c) - c`` directly, skipping the iterative loop of ``run_extended_lengyel_solver``, so it
    is cheap, needs no loop convergence, and returns only the seed fraction.
    """
    inputs = replace(inputs, separatrix_electron_density=separatrix_electron_density / n20_to_m3, target_electron_temp=target_electron_temp)
    with np.errstate(all="ignore"):
        state = solve_inverse_steady_state_at_target(inputs)
    return state.seed_impurity_concentration if isinstance(state, SteadyState) else np.nan


def _find_peak_seed_fraction(inputs: ModelInputs, separatrix_electron_density: float, min_temp: float) -> tuple[float, float]:
    """Search ``(min_temp, PEAK_SEARCH_MAX_TEMP]`` for the maximum of ``c_z(T_t)``, returning its target temperature and seed fraction.

    ``min_temp`` is excluded so a monotonic ``c_z`` peaks just below ``c_z(min_temp)``; an undefined ``c_z`` counts as -inf.
    """
    temperature_grid = np.geomspace(min_temp, PEAK_SEARCH_MAX_TEMP, PEAK_SEARCH_POINTS + 1)[1:]

    def negative_seed_fraction(log_temp: float) -> float:
        seed_fraction = bracket_inverse_seed_fraction(inputs, separatrix_electron_density, float(np.exp(log_temp)))
        return -seed_fraction if np.isfinite(seed_fraction) else np.inf

    grid_values = np.array([negative_seed_fraction(np.log(temp)) for temp in temperature_grid])
    best = int(np.argmin(grid_values))
    if not np.isfinite(grid_values[best]):
        return np.nan, np.nan
    lower = np.log(temperature_grid[max(best - 1, 0)])
    upper = np.log(temperature_grid[min(best + 1, temperature_grid.size - 1)])
    refined = minimize_scalar(negative_seed_fraction, bounds=(lower, upper), method="bounded", options={"xatol": 1e-4})
    if refined.fun > grid_values[best]:
        return float(temperature_grid[best]), float(-grid_values[best])
    return float(np.exp(refined.x)), float(-refined.fun)


def find_multiple_roots_boundary(
    inputs: ModelInputs, target_electron_temp: float, density_range: tuple[float, float], rtol: float = 1e-4
) -> MultipleRootsBoundary | None:
    """Find the density above which the seeding that holds ``target_electron_temp`` gives a single root.

    Hot and unstable roots exist while the peak of ``c_z(T_t)`` above ``target_electron_temp`` exceeds the seed fraction
    needed at it. Returns None unless that excess falls through zero across ``density_range`` (m^-3, ascending).
    """

    def peak_excess(log_density: float) -> float:
        density = float(np.exp(log_density))
        seed_fraction = bracket_inverse_seed_fraction(inputs, density, target_electron_temp)
        _, peak_seed_fraction = _find_peak_seed_fraction(inputs, density, target_electron_temp)
        # No positive c_z above the target means no hot root: a fixed negative excess stands in for the undefined one.
        if not (np.isfinite(peak_seed_fraction) and np.isfinite(seed_fraction)):
            return -1.0
        return peak_seed_fraction - seed_fraction

    log_lower, log_upper = np.log(density_range[0]), np.log(density_range[1])
    if not (peak_excess(log_lower) > 0.0 > peak_excess(log_upper)):
        return None
    density = float(np.exp(brentq(peak_excess, log_lower, log_upper, xtol=rtol, rtol=1e-6)))
    peak_temp, peak_seed_fraction = _find_peak_seed_fraction(inputs, density, target_electron_temp)
    return MultipleRootsBoundary(density, peak_temp, peak_seed_fraction)


def find_no_seeding_boundary(
    inputs: ModelInputs, target_electron_temp: float, density_range: tuple[float, float], rtol: float = 1e-6
) -> float | None:
    """Find the density (m^-3) above which ``target_electron_temp`` needs no seeding.

    Roots the unseeded power-balance residual rather than ``c_z``, which the inverse solve reports as NaN below zero.
    Returns None unless the residual falls through zero across ``density_range`` (m^-3, ascending).
    """

    def unseeded_residual(log_density: float) -> float:
        inputs_at_density = replace(inputs, separatrix_electron_density=float(np.exp(log_density)) / n20_to_m3)
        with np.errstate(all="ignore"):
            return PowerBalance.at(inputs_at_density, target_electron_temp).residual(0.0)

    log_lower, log_upper = np.log(density_range[0]), np.log(density_range[1])
    if not (unseeded_residual(log_lower) > 0.0 > unseeded_residual(log_upper)):
        return None
    return float(np.exp(brentq(unseeded_residual, log_lower, log_upper, xtol=rtol)))
