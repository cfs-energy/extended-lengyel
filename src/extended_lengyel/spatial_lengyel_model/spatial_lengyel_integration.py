"""Integrate the spatial Lengyel model from the cc interface (near the target) to the upstream point."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

from ..iterative_solver.physics import heat_entry_profile
from .spatial_lengyel_ode import RadiatedPowerCoefficient, spatial_lengyel_change_in_state_vector


# Relative to the cc-interface flux; a q below this is non-physical, not roundoff around a drained leg.
_Q_PARALLEL_ZERO_RTOL = 1e-6


@dataclass(frozen=True)
class SpatialLengyelResult:
    """Endpoint state and per-leg flux-expansion diagnostics from the spatial Lengyel integration.

    All quantities are SI magnitudes (q in W/m^2, n_e in m^-3, T_e in eV). ``tB_*`` is the
    exact flux-expansion term for that leg, ``- integral (q_parallel**2 / B) dB`` (> 0 for B
    decreasing upstream). ``cc -> div`` is the divertor (target-to-X-point) leg, ``div -> u``
    the main-chamber (X-point-to-upstream) leg.
    """

    converged: bool
    # Divertor entrance (X-point), divertor-leg side (before the b_q broadening jump)
    divertor_entrance_q_parallel: float
    divertor_entrance_electron_density: float
    divertor_entrance_electron_temp: float
    # Upstream
    q_parallel: float
    separatrix_electron_density: float
    separatrix_electron_temp: float
    # Exact per-leg flux-expansion diagnostics
    tB_cc_div: float
    tB_div_u: float


def integrate_spatial_lengyel(
    *,
    electron_density_at_cc_interface: float,  # m^-3
    electron_temp_at_cc_interface: float,  # eV
    q_parallel_at_cc_interface: float,  # W/m^2
    radiated_power_coefficient: RadiatedPowerCoefficient,
    divertor_heat_conductivity_factor: float,
    upstream_heat_conductivity_factor: float,
    heat_flux_broadening_factor: float,
    s_parallel_at_cc_interface: float,  # m
    divertor_parallel_length: float,  # m
    parallel_connection_length: float,  # m
    toroidal_flux_expansion: float = 1.0,
    flux_expansion_upstream_to_xpoint: float = 1.0,
    ode_method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"],
    ode_rtol: float,
    ode_atol: float,
    assume_point_heat_source_for_divertor: bool = True,
    assume_point_heat_source_for_main_chamber: bool = True,
) -> SpatialLengyelResult:
    """Integrate the spatial Lengyel model from the cc-interface (near target) to upstream.

    The integration proceeds in two legs: ``cc -> div`` (target to X-point) using the
    divertor heat-conductivity factor, then ``div -> u`` (X-point to upstream) using the
    upstream one. At the divertor entrance the heat flux is broadened by
    ``heat_flux_broadening_factor`` (b_q), matching the reduced model's step treatment of
    the X-point. The field strength varies linearly with a constant gradient within each
    leg, running ``B_t`` (cc/target) -> ``B_xpt`` (X-point) -> ``B_u`` (upstream); only the
    ratios ``toroidal_flux_expansion`` (B_u/B_t) and ``flux_expansion_upstream_to_xpoint`` (B_u/B_xpt)
    enter (default 1.0 = no flux expansion, inert term). With both at 1.0 the field-gradient state is
    not integrated, so it cannot perturb the step-size control.

    The heat-entry switches select each leg's profile through ``heat_entry_profile``. Uniform entry is
    parametrised by the flux at the leg's start, since the integration runs target to upstream: q/B falls
    linearly to zero at the leg's far end without radiation, so on the main-chamber leg q_u is zero. Heat
    that entered along the divertor leg is handed back at the X-point, so the main-chamber leg starts from
    the same flux as with a point source, as in the conduction ladder.

    ``ode_atol`` is relative to the cc-interface magnitude of each state. Floating-point overflow or underflow, a
    failed solve, or a non-finite or non-positive end state counts as non-convergence; other warnings are emitted
    as usual and the result is judged on its validity.

    Returns all-NaN with ``converged=False`` if either leg fails to integrate.
    """
    # Field strengths (B_u as reference; only ratios enter). B varies linearly in s within each
    # leg, so dB/ds is a constant per leg (a globally constant gradient corresponds to B_xpt at
    # the linear interpolant of B_t and B_u).
    field_strength_at_target = 1.0 / toroidal_flux_expansion
    field_strength_at_xpt = 1.0 / flux_expansion_upstream_to_xpoint
    field_strength_upstream = 1.0
    leg1_length = divertor_parallel_length - s_parallel_at_cc_interface
    leg2_length = parallel_connection_length - divertor_parallel_length
    field_gradient_cc_div = (field_strength_at_xpt - field_strength_at_target) / leg1_length
    field_gradient_div_u = (field_strength_upstream - field_strength_at_xpt) / leg2_length
    track_flux_expansion_integral = bool(field_gradient_cc_div != 0.0 or field_gradient_div_u != 0.0)

    state_scales = [q_parallel_at_cc_interface, electron_density_at_cc_interface, electron_temp_at_cc_interface]
    if track_flux_expansion_integral:
        state_scales.append(q_parallel_at_cc_interface**2)
    atol_vector = [ode_atol * scale for scale in state_scales]

    def strict_change_in_state_vector(*args):
        # Scoped to the physics: scipy's own step-size arithmetic underflows harmlessly (nextafter at s = 0).
        with np.errstate(over="raise", under="raise"):
            return spatial_lengyel_change_in_state_vector(*args)

    def integrate_leg(s_span, y0, heat_conductivity_factor, field_strength_at_start, field_gradient, assume_point_heat_source):
        entry_rate_per_field = 0.0
        if heat_entry_profile(assume_point_heat_source).source_shape != "none":
            entry_rate_per_field = y0[0] / field_strength_at_start / (s_span[1] - s_span[0])
        return solve_ivp(
            strict_change_in_state_vector,
            s_span,
            # The cumulative integral (q^2 / B) dB restarts at zero on each leg.
            y0=[*y0, 0.0] if track_flux_expansion_integral else list(y0),
            args=(
                radiated_power_coefficient,
                heat_conductivity_factor,
                s_span[0],
                field_strength_at_start,
                field_gradient,
                entry_rate_per_field,
                track_flux_expansion_integral,
            ),
            method=ode_method,
            rtol=ode_rtol,
            atol=atol_vector,
        )

    # The ODE can probe states the stepper rejects; treat a floating-point over/underflow in the physics as
    # non-convergence rather than poisoning the caller.
    try:
        res1 = integrate_leg(
            (s_parallel_at_cc_interface, divertor_parallel_length),
            (q_parallel_at_cc_interface, electron_density_at_cc_interface, electron_temp_at_cc_interface),
            divertor_heat_conductivity_factor,
            field_strength_at_target,
            field_gradient_cc_div,
            assume_point_heat_source_for_divertor,
        )
        divertor_exit_q_parallel = res1.y[0, -1]
        if heat_entry_profile(assume_point_heat_source_for_divertor).source_shape != "none":
            divertor_exit_q_parallel = (
                divertor_exit_q_parallel + q_parallel_at_cc_interface * field_strength_at_xpt / field_strength_at_target
            )
        res2 = integrate_leg(
            (divertor_parallel_length, parallel_connection_length),
            (divertor_exit_q_parallel * heat_flux_broadening_factor, res1.y[1, -1], res1.y[2, -1]),
            upstream_heat_conductivity_factor,
            field_strength_at_xpt,
            field_gradient_div_u,
            assume_point_heat_source_for_main_chamber,
        )
        end_state = np.concatenate([res1.y[:3, -1], res2.y[:3, -1]])
        # q may drain to zero (uniform entry, no radiation), where rounding can leave a tiny negative residual.
        q_floor = -_Q_PARALLEL_ZERO_RTOL * q_parallel_at_cc_interface
        positive_enough = end_state[[1, 2, 4, 5]] > 0.0
        model_success = bool(
            res1.success
            and res2.success
            and np.all(np.isfinite(end_state))
            and np.all(positive_enough)
            and end_state[0] > q_floor
            and end_state[3] > q_floor
        )
    except (ValueError, IndexError, FloatingPointError):
        model_success = False

    if not model_success:
        nan = float("nan")
        return SpatialLengyelResult(False, nan, nan, nan, nan, nan, nan, nan, nan)

    # t_B = - integral (q^2 / B) dB, accumulated exactly as the fourth state (zero when the field is uniform).
    return SpatialLengyelResult(
        converged=True,
        divertor_entrance_q_parallel=res1.y[0, -1],
        divertor_entrance_electron_density=res1.y[1, -1],
        divertor_entrance_electron_temp=res1.y[2, -1],
        q_parallel=res2.y[0, -1],
        separatrix_electron_density=res2.y[1, -1],
        separatrix_electron_temp=res2.y[2, -1],
        tB_cc_div=-res1.y[3, -1] if track_flux_expansion_integral else 0.0,
        tB_div_u=-res2.y[3, -1] if track_flux_expansion_integral else 0.0,
    )
