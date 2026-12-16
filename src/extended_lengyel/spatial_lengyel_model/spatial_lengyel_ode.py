"""The ODEs solved by the spatial Lengyel model, and the cooling-curve sources that feed them."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from ..atomic_data.adas import AtomicSpeciesAdasData
    from ..atomic_data.interpolators import RadiationIntegralInterpolator

# (electron_density [m^-3], electron_temp [eV]) -> concentration-weighted cooling curve sum_z c_z L_z [W m^3]
RadiatedPowerCoefficient = Callable[[float, float], float]


def adas_radiated_power_coefficient(
    impurity_adas_data: AtomicSpeciesAdasData, seed_impurity_concentration: float
) -> RadiatedPowerCoefficient:
    """Cooling curve of one seed impurity from the 2D (n_e, T_e) ADAS data."""

    def radiated_power_coefficient(electron_density: float, electron_temp: float) -> float:
        return (
            cast("float", impurity_adas_data.radiative_power_coeff.unitless_eval(electron_density, electron_temp))
            * seed_impurity_concentration
        )

    return radiated_power_coefficient


def cooling_curve(radiation_integral: RadiationIntegralInterpolator, electron_temp: float, *, rel_step: float = 1e-3) -> float:
    """Evaluate the weighted impurity cooling curve ``sum_z w_z L_z(T_e)`` (W m^3) at ``electron_temp`` (eV).

    ``RadiationIntegralInterpolator.unitless_eval(a, b)`` returns ``integral_a^b sum_z w_z L_z(T) sqrt(T) dT``;
    the integrand at the upper limit is recovered by a central difference, and dividing by ``sqrt(T_e)`` leaves
    the cooling curve. An empty integrator returns 0.
    """
    if radiation_integral.is_empty:
        return 0.0
    h = rel_step * electron_temp
    # unitless_eval clamps stop = max(stop, start); here stop > start so it is a plain integral.
    integrand = radiation_integral.unitless_eval(electron_temp - h, electron_temp + h) / (2.0 * h)  # sum_z w_z L_z sqrt(T)
    return float(integrand) / np.sqrt(electron_temp)


def radiation_integral_radiated_power_coefficient(
    seed_impurity_radiation_integral: RadiationIntegralInterpolator,
    fixed_impurity_radiation_integral: RadiationIntegralInterpolator,
    seed_impurity_concentration: float,
) -> RadiatedPowerCoefficient:
    """Cooling curve of the seed and fixed impurities from the 1D (T_e only) radiation integrals the reduced solver uses."""

    def radiated_power_coefficient(_electron_density: float, electron_temp: float) -> float:
        return seed_impurity_concentration * cooling_curve(seed_impurity_radiation_integral, electron_temp) + cooling_curve(
            fixed_impurity_radiation_integral, electron_temp
        )

    return radiated_power_coefficient


def spatial_lengyel_change_in_state_vector(
    s_parallel: float,
    state_vector,
    radiated_power_coefficient: RadiatedPowerCoefficient,
    heat_conductivity_factor: float,
    s_start: float = 0.0,
    field_strength_at_start: float = 1.0,
    field_gradient: float = 0.0,
    entry_rate_per_field: float = 0.0,
    track_flux_expansion_integral: bool = False,
):
    """Derivative of the state vector w.r.t. the parallel coordinate.

    The state vector is ``(q_parallel, n_e, T_e)``, plus ``integral (q_parallel**2 / B) dB`` when
    ``track_flux_expansion_integral`` is set (a leg's ``t_B`` is its negative). ``heat_conductivity_factor`` is
    ``kappa_e0/heat_conductivity_reduction_factor``. The field varies linearly,
    ``B(s) = field_strength_at_start + field_gradient*(s - s_start)``, and ``q_parallel*(1/B)dB/ds`` is the
    conservative-form flux-expansion correction (zero for a uniform field). ``entry_rate_per_field`` removes
    ``entry_rate_per_field * B`` from dq/ds for heat entering uniformly along the leg: q/B falls linearly in s and,
    with ``entry_rate_per_field = (q/B)_start / L_leg``, reaches zero at the leg's end without radiation.
    """
    q_parallel_profile, electron_density, electron_temp = state_vector[:3]
    field_strength = field_strength_at_start + field_gradient * (s_parallel - s_start)

    radiated_power = radiated_power_coefficient(electron_density, electron_temp) * electron_density**2  # W / m^3

    change_in_electron_temp = q_parallel_profile / (heat_conductivity_factor * electron_temp**2.5)  # eV / m
    change_in_parallel_heat_flux = (
        radiated_power + q_parallel_profile * field_gradient / field_strength - entry_rate_per_field * field_strength
    )  # W / m^3
    change_in_electron_density = -electron_density / electron_temp * change_in_electron_temp

    change_in_state_vector = (change_in_parallel_heat_flux, change_in_electron_density, change_in_electron_temp)
    if track_flux_expansion_integral:
        return (*change_in_state_vector, q_parallel_profile**2 * field_gradient / field_strength)  # (q^2/B) dB/ds
    return change_in_state_vector
