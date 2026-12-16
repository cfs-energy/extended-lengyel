"""Unified iterative solver for the four extended Lengyel model variants.

The four public models (forward/inverse, with/without a divertor neutral
pressure constraint) share a single iteration loop, parameterized by:

- ``mode="forward"``: the impurity fraction is given and the target electron
  temperature is found by relaxed fixed-point iteration.
- ``mode="inverse"``: the target electron temperature is given and the required
  impurity fraction is solved for directly each iteration (no relaxation, unless that fails to converge).
- ``fixed_neutral_pressure=True``: the separatrix electron density is unknown and is iterated so
  that the computed divertor neutral pressure matches the required one.
"""

from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

import numpy as np

from extended_lengyel.atomic_data.interpolators import RadiationIntegralInterpolator, MeanChargeInterpolator

from .constants import CONVERGENCE, FRACTION_OF_POWER_IN_FIRST_LAMBDA_Q, MA_to_A, MW_to_W, n20_to_m3
from .physics import (
    CCLossVariables,
    GeometryVariables,
    TargetVariables,
    calc_alpha_t,
    calc_cc_interface_temp,
    calc_cc_losses,
    calc_f_other,
    calc_flux_tube_geometry,
    calc_reduced_electron_heat_conductivity,
    calc_lambda_q,
    calc_lengyel_integrals,
    calc_q_parallel,
    calc_separatrix_total_pressure_from_upstream_state,
    calc_target_electron_temp_basic,
    calc_target_postprocessing,
    calc_tB,
    calc_temperature_at_xlgl_points,
    calc_z_effective_at_temperature,
    relax,
)
from .anderson import INVERSE_ANDERSON_SCALES_FNP, anderson_step, anderson_step_linear
from .inverse_root import PowerBalance, SteadyState, solve_inverse_steady_state_at_target
from .status import SolverFailure, SolverStatus

# Relaxation factor of the warm-started inverse restart, which relaxes every iterated quantity so it stays at the steady state it starts from.
ROBUST_RELAXATION_FACTOR = 0.4


@dataclass(frozen=True)
class ModelInputs:
    """Model inputs as unitless magnitudes (SI except temperatures in eV, densities in n20, ion mass in amu)."""

    power_crossing_separatrix: float  # W
    heat_flux_broadening_factor: float
    seed_impurity_radiation_integral: RadiationIntegralInterpolator
    seed_impurity_mean_charge: MeanChargeInterpolator
    magnetic_field_on_axis: float  # T
    plasma_current: float  # A
    parallel_connection_length: float  # m
    divertor_parallel_length: float  # m
    major_radius: float  # m
    minor_radius: float  # m
    elongation_psi95: float
    triangularity_psi95: float
    target_angle_of_incidence: float  # rad
    fraction_of_P_SOL_to_divertor: float
    fixed_impurity_radiation_integral: RadiationIntegralInterpolator
    fixed_impurity_mean_charge: MeanChargeInterpolator
    average_ion_mass: float  # amu
    sheath_heat_transmission_factor: float
    ratio_of_upstream_to_average_poloidal_field: float
    wall_temperature: float  # K
    SOL_conduction_fraction: float
    ratio_of_molecular_to_ion_mass: float
    separatrix_mach_number: float
    separatrix_ratio_of_ion_to_electron_temp: float
    separatrix_ratio_of_electron_to_ion_density: float
    target_ratio_of_ion_to_electron_temp: float
    target_ratio_of_electron_to_ion_density: float
    target_mach_number: float
    target_ion_adiabatic_index: float
    toroidal_flux_expansion: float  # R_t/R_u = B_u/B_t
    maximum_iterations: int
    # Pressure broadening and divertor enrichment. Defaults of 1.0 reproduce the published
    # model. heat_flux_broadening_factor is the heat-flux broadening b_q;
    # pressure_broadening_factor is the pressure broadening b_pres (divertor static pressure =
    # n_eu*T_eu/b_pres; equivalently divertor density = n_eu/b_pres, since T_e is continuous at the X-point);
    # divertor_enrichment_factor is f_enrich (main-chamber concentration = c_z/f_enrich).
    pressure_broadening_factor: float = 1.0
    divertor_enrichment_factor: float = 1.0
    # X-point flux expansion B_u/B_xpt, the X-point analogue of toroidal_flux_expansion (B_u/B_t). Together
    # they track magnetic flux expansion on both conduction legs (u<->xpt and xpt<->t): they set the per-leg
    # mean field in the conduction ladder (calc_temperature_at_xlgl_points) and the per-leg field factors in
    # t_B (calc_tB). At the default 1.0 there is no flux expansion and both are inert.
    flux_expansion_upstream_to_xpoint: float = 1.0
    # Heat entry per conduction leg, read through physics.heat_entry_profile: True is a point source (7/2),
    # False is uniform entry along the leg (7/4).
    assume_point_heat_source_for_divertor: bool = True
    assume_point_heat_source_for_main_chamber: bool = True
    # Share of the power reaching this divertor (fraction_of_P_SOL_to_divertor) carried in the first lambda_q.
    fraction_of_power_in_first_lambda_q: float = FRACTION_OF_POWER_IN_FIRST_LAMBDA_Q
    # Mode-specific inputs: forward models set seed_impurity_concentration, inverse models set
    # target_electron_temp; fixed-neutral-pressure variants set required_target_neutral_pressure
    # instead of separatrix_electron_density.
    seed_impurity_concentration: float | None = None
    target_electron_temp: float | None = None  # eV
    separatrix_electron_density: float | None = None  # n20
    required_target_neutral_pressure: float | None = None  # Pa
    # Raise SolverFailure on a non-converged solve instead of returning NaN with a status code.
    raise_on_failure: bool = False
    # Forward loop with free neutral pressure only: True tries Anderson-accelerated mixing before the plain loop; False runs the
    # plain loop alone, with no root scan, so root_branch has no effect, and it can return a hotter root or hit the iteration cap.
    use_anderson_acceleration: bool = True
    # Free-neutral-pressure forward solve: "coldest" returns the coldest loop-attractor steady state (found by a power-balance scan);
    # "hot" returns the one the loop reaches from its default start, which is faster but can skip a colder steady state.
    root_branch: str = "coldest"

    def require(
        self,
        name: Literal[
            "seed_impurity_concentration", "target_electron_temp", "separatrix_electron_density", "required_target_neutral_pressure"
        ],
    ) -> float:
        """The mode-specific input ``name``, which the model variant being solved needs to be set."""
        value = getattr(self, name)
        if value is None:
            raise ValueError(f"{name} must be set for this model variant")
        return value

    @classmethod
    def from_wrapper_args(cls, target_neutral_pressure: float | None = None, **kwargs: Any) -> "ModelInputs":
        """Build ModelInputs from the public wrapper arguments (magnitudes in the declared input units)."""
        if kwargs.get("fixed_impurity_radiation_integral") is None:
            kwargs["fixed_impurity_radiation_integral"] = RadiationIntegralInterpolator.empty()
        if kwargs.get("fixed_impurity_mean_charge") is None:
            kwargs["fixed_impurity_mean_charge"] = MeanChargeInterpolator.empty()

        # To the ModelInputs units: SI except temperatures in eV, densities in n20 and ion mass in amu
        kwargs["maximum_iterations"] = _as_iteration_count(kwargs["maximum_iterations"])
        kwargs["plasma_current"] = kwargs["plasma_current"] * MA_to_A
        kwargs["target_angle_of_incidence"] = np.deg2rad(kwargs["target_angle_of_incidence"])
        kwargs["power_crossing_separatrix"] = kwargs["power_crossing_separatrix"] * MW_to_W
        if kwargs.get("separatrix_electron_density") is not None:
            kwargs["separatrix_electron_density"] = kwargs["separatrix_electron_density"] / n20_to_m3

        return cls(required_target_neutral_pressure=target_neutral_pressure, **kwargs)


def _as_iteration_count(value: Any) -> int:
    """``maximum_iterations`` as an int; YAML reads ``1e3`` as a float."""
    count = float(value)
    if not np.isfinite(count) or count != int(count):
        raise ValueError(f"maximum_iterations must be a whole number, not {value!r}")
    return int(count)


@dataclass
class SolverResult:
    """Solver outputs as unitless magnitudes (same conventions as ModelInputs)."""

    seed_impurity_concentration: float
    target_electron_temp: float  # eV
    separatrix_electron_density: float  # n20
    separatrix_electron_temp: float  # eV
    alpha_t: float
    q_parallel: float  # W/m^2
    separatrix_z_effective: float
    target_electron_flux: float  # m^-2 s^-1
    target_neutral_pressure: float  # Pa
    heat_flux_perp_to_target: float  # W/m^2
    SOL_momentum_loss_fraction: float
    SOL_power_loss_fraction: float
    separatrix_total_pressure: float  # Pa
    divertor_entrance_electron_temp: float  # eV
    divertor_z_effective: float
    lambda_q: float  # m, outboard midplane
    target_q_parallel: float  # W/m^2
    q_parallel_at_cc_interface: float  # W/m^2
    converged: bool
    status: SolverStatus = SolverStatus.CONVERGED
    iterations: int = 0


ATTRACTOR_STEP = 1e-3  # relative step of the one-sided attractor test
HOT_START_TEMPS = (30.0, 300.0)  # [eV] Anderson restarts after a capped relaxed loop; hot roots sit above the default start


def is_attractor(p: ModelInputs, target_electron_temp: float) -> bool:
    """Test whether a forward root is an attractor of the relaxed loop: the balance residual falls with T_et there, and rises at an unstable root.

    One evaluation just above the root, where the residual is ~0 so its sign is the slope's; the step is far outside the loop's convergence tolerance.
    """
    t_et = target_electron_temp * (1.0 + ATTRACTOR_STEP)
    with np.errstate(all="ignore"):
        residual = PowerBalance.at(p, t_et).residual(p.require("seed_impurity_concentration"))
    return residual <= 0.0


def run_extended_lengyel_solver(p: ModelInputs, mode: Literal["forward", "inverse"], fixed_neutral_pressure: bool) -> SolverResult:
    """Solve one model variant; a failure is NaN plus a status code, or a SolverFailure when ``p.raise_on_failure``."""
    result = _solve(p, mode, fixed_neutral_pressure)
    if p.raise_on_failure and not result.converged:
        raise SolverFailure(result.status)
    return result


def _solve(p: ModelInputs, mode: Literal["forward", "inverse"], fixed_neutral_pressure: bool) -> SolverResult:
    """Run the unified extended Lengyel iteration loop for the requested model variant.

    The inverse loop updates alpha_t and the divertor Z_eff unrelaxed, which can 2-cycle at high target
    temperature, so a non-converged inverse solve (without a fixed neutral pressure) falls back through
    a second attempt, so no plain-loop result changes:

    1. unrelaxed loop; 2. a bracketed root solve of the steady-state balance (``inverse_root``) and a loop restarted at
    its root, which reports ``NO_ROOT`` when the requested target temperature is unreachable. ``iterations`` sums every attempt.
    """
    if mode == "forward" and not fixed_neutral_pressure:
        return _solve_forward(p)
    if fixed_neutral_pressure:
        return _solve_fixed_neutral_pressure(p, mode)
    # Failed attempts may pass through invalid values on their way to NaN; only the final one's are reported.
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        result = _iterate(p, mode, fixed_neutral_pressure)
        if result.status == SolverStatus.CONVERGED:
            return result
        if result.status == SolverStatus.UNPHYSICAL:
            # The loop's negative fixed point need not be a root of the balance (it can sit across a gap where the balance is undefined),
            # so the bracketed solve names the failure, keeping both paths' labels equal.
            verdict = solve_inverse_steady_state_at_target(p)
            return result if isinstance(verdict, SteadyState) else replace(result, status=verdict)
        restarted = _inverse_from_steady_state(p, result)
        return replace(restarted, iterations=result.iterations + restarted.iterations)


def _solve_fixed_neutral_pressure(p: ModelInputs, mode: Literal["forward", "inverse"]) -> SolverResult:
    """Fixed-neutral-pressure solve: the plain loop, then Anderson mixing (density included) only when it hit the iteration cap or diverged.

    A failure status describes how the loop ended; it does not say whether a steady state exists.
    """
    plain = _iterate(p, mode, True)
    if plain.status not in (SolverStatus.ITERATION_CAP, SolverStatus.DIVERGED):
        return plain
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        accelerated = _iterate(p, mode, True, accelerate=True)
    result = accelerated if accelerated.status in (SolverStatus.CONVERGED, SolverStatus.UNPHYSICAL) else plain
    return replace(result, iterations=plain.iterations + accelerated.iterations)


def _solve_forward(p: ModelInputs) -> SolverResult:
    """Free-neutral-pressure forward solve; ``root_branch="coldest"`` (default) starts from the coldest attractor root of the power-balance scan; ``use_anderson_acceleration=False`` runs the plain loop alone (``root_branch`` is only validated).

    The scan also settles the failure label: no root at all is NO_ROOT. Roots the scan cannot resolve (outside its range, or
    a pair closer than its spacing) and any other scan miss fall back to the loop of ``_solve_forward_hot``.
    """
    if p.root_branch not in ("coldest", "hot"):
        raise ValueError(f"root_branch must be 'coldest' or 'hot', not {p.root_branch!r}")
    if not p.use_anderson_acceleration:
        return _iterate(p, "forward", False)
    if p.root_branch == "hot":
        return _solve_forward_hot(p)
    from .forward_roots import coldest_attractor_root, solve_forward_at_root

    root, found_root = coldest_attractor_root(p)
    if root is not None:
        result = solve_forward_at_root(p, root)
        if result.converged:
            return result
    result = _solve_forward_hot(p)
    if not found_root and not result.converged:
        return replace(result, status=SolverStatus.NO_ROOT)
    return result


def _solve_forward_hot(p: ModelInputs) -> SolverResult:
    """The loop from its default start: Anderson first (several times fewer iterations, no oscillation), then the relaxed loop, then hot-start Anderson.

    A converged unstable root is reported UNPHYSICAL; restarts at ``HOT_START_TEMPS`` follow a capped relaxed loop.
    """
    accelerated = _iterate(p, "forward", False, accelerate=True)
    if accelerated.converged and is_attractor(p, accelerated.target_electron_temp):
        return accelerated
    plain = _iterate(p, "forward", False)
    iterations = accelerated.iterations + plain.iterations
    if plain.status == SolverStatus.ITERATION_CAP:
        # Hot roots are out of reach of the default cold start; retry Anderson from warmer target temperatures.
        for start in HOT_START_TEMPS:
            hot = _iterate(p, "forward", False, accelerate=True, initial_target_electron_temp=start)
            iterations += hot.iterations
            if hot.converged and is_attractor(p, hot.target_electron_temp):
                return replace(hot, iterations=iterations)
    if plain.converged and not is_attractor(p, plain.target_electron_temp):
        plain = _as_failure(plain, SolverStatus.UNPHYSICAL)
    return replace(plain, iterations=iterations)


def _inverse_from_steady_state(p: ModelInputs, failed: SolverResult) -> SolverResult:
    """Last inverse fallback: bracketed steady-state solve, then the loop restarted at that fixed point to assemble the result."""
    if p.maximum_iterations <= 0:  # the restart could not run, which would read as NO_ROOT
        return failed
    steady_state = solve_inverse_steady_state_at_target(p)
    if not isinstance(steady_state, SteadyState):
        return replace(failed, status=steady_state, iterations=0)  # the caller already counted the failed attempt
    warm = _iterate(p, "inverse", False, robust=True, warm_start=steady_state)
    return warm if warm.status == SolverStatus.CONVERGED else replace(warm, status=SolverStatus.NO_ROOT)


@dataclass
class _IterationState:
    """The quantities one ``_iterate`` run carries between its steps and iterations."""

    separatrix_electron_density: float  # n20
    seed_impurity_concentration: float = np.nan
    target_electron_temp: float = np.nan  # eV
    electron_temp_at_cc_interface: float = np.nan  # eV
    divertor_entrance_electron_temp: float = np.nan  # eV
    separatrix_electron_temp: float = 100.0  # eV
    alpha_t: float = 0.0
    # Upstream Z_eff, carried across iterations to set the main-chamber leg's heat-conductivity factor
    separatrix_z_effective: float = 1.0
    divertor_z_effective: float = np.nan
    q_parallel_at_cc_interface: float = np.nan
    prev_seed_impurity_concentration: float = np.nan
    prev_target_electron_temp: float = np.nan
    prev_divertor_entrance_electron_temp: float = np.nan
    prev_separatrix_electron_temp: float = np.nan
    prev_alpha_t: float = np.nan
    prev_divertor_z_effective: float = np.nan
    prev_separatrix_z_effective: float = np.nan
    prev_q_parallel_at_cc_interface: float = np.nan
    # With a fixed neutral pressure, convergence is blocked for one iteration after any guard trips
    convergence_allowed: bool = False
    # Recomputed every iteration and read by the final result
    losses: CCLossVariables = field(init=False)
    lambda_q: float = field(init=False)
    q_parallel: float = field(init=False)
    divertor_heat_conductivity_factor: float = field(init=False)
    upstream_heat_conductivity_factor: float = field(init=False)
    separatrix_total_pressure: float = field(init=False)
    SOL_power_loss_fraction: float = field(init=False)
    target_q_parallel: float = field(init=False)
    new_separatrix_electron_density: float = field(init=False)
    post: TargetVariables = field(init=False)


def _initial_state(
    p: ModelInputs,
    mode: Literal["forward", "inverse"],
    fixed_neutral_pressure: bool,
    warm_start: SteadyState | None,
    initial_target_electron_temp: float | None,
) -> _IterationState:
    """Starting values of the iteration: the defaults, a target temperature to start from, or a known fixed point."""
    if fixed_neutral_pressure:
        s = _IterationState(separatrix_electron_density=0.265 * p.require("required_target_neutral_pressure") ** 0.31)  # in n20 units
    else:
        s = _IterationState(separatrix_electron_density=p.require("separatrix_electron_density"))

    if mode == "inverse":
        # Target temperature is fixed, so the convection-layer losses are loop-invariant
        s.losses = calc_cc_losses(p.require("target_electron_temp"))
        s.target_electron_temp = p.require("target_electron_temp")
        s.electron_temp_at_cc_interface = calc_cc_interface_temp(s.target_electron_temp, s.losses)
    else:
        s.seed_impurity_concentration = p.require("seed_impurity_concentration")
        s.target_electron_temp = 2.0  # eV
        s.electron_temp_at_cc_interface = 2.5  # eV
        s.divertor_entrance_electron_temp = 50.0  # eV
        if initial_target_electron_temp is not None:
            s.target_electron_temp = initial_target_electron_temp
            s.electron_temp_at_cc_interface = calc_cc_interface_temp(s.target_electron_temp, calc_cc_losses(s.target_electron_temp))

    if warm_start is not None:
        if mode == "forward":
            s.target_electron_temp = s.prev_target_electron_temp = warm_start.target_electron_temp
            s.electron_temp_at_cc_interface = calc_cc_interface_temp(s.target_electron_temp, calc_cc_losses(s.target_electron_temp))
            s.divertor_entrance_electron_temp = s.prev_divertor_entrance_electron_temp = warm_start.divertor_entrance_electron_temp
            s.prev_q_parallel_at_cc_interface = warm_start.q_parallel_at_cc_interface
        s.seed_impurity_concentration = s.prev_seed_impurity_concentration = warm_start.seed_impurity_concentration
        s.separatrix_electron_temp = s.prev_separatrix_electron_temp = warm_start.separatrix_electron_temp
        s.alpha_t = s.prev_alpha_t = warm_start.alpha_t
        s.divertor_z_effective = s.prev_divertor_z_effective = warm_start.divertor_z_effective
        s.separatrix_z_effective = s.prev_separatrix_z_effective = warm_start.separatrix_z_effective
    return s


def _iterate(
    p: ModelInputs,
    mode: Literal["forward", "inverse"],
    fixed_neutral_pressure: bool,
    robust: bool = False,
    warm_start: SteadyState | None = None,
    accelerate: bool = False,
    initial_target_electron_temp: float | None = None,
) -> SolverResult:
    """The iteration loop; a failure is NaN outputs with the status and the iterations spent.

    ``robust`` (inverse only, not with ``accelerate``) clamps the impurity fraction at 0 inside Z_eff and relaxes every iterated
    quantity by ROBUST_RELAXATION_FACTOR; ``warm_start`` starts at a known fixed point instead of the defaults. ``accelerate``
    (not for the inverse with free neutral pressure) replaces the relaxation by Anderson mixing of the iterated quantities;
    ``initial_target_electron_temp`` (forward) starts the loop at that target temperature, with the cc interface consistent with it.
    """
    # Inverse with fixed neutral pressure clamps alpha_t and the divertor Z_eff at 0: its direct solve can give a negative impurity fraction.
    clamp_negative_values = mode == "inverse" and fixed_neutral_pressure

    if p.maximum_iterations <= 0:  # no iterate exists to report: the all-NaN result of an exhausted cap, with no iterations spent
        return SolverResult(**_nan_outputs(), converged=False, status=SolverStatus.ITERATION_CAP, iterations=0)

    geo = calc_flux_tube_geometry(p)
    f_other = calc_f_other(p)  # loop-invariant
    s = _initial_state(p, mode, fixed_neutral_pressure, warm_start, initial_target_electron_temp)

    anderson_history: list = []
    for it in range(p.maximum_iterations):
        if mode == "inverse" and it == 0 and warm_start is None:
            s.divertor_z_effective = 1.0
        state_in = _mixing_state(s, mode, fixed_neutral_pressure) if accelerate else None
        _conduction_step(s, p, geo, mode, clamp_negative_values)

        if mode == "forward":
            current, previous = _forward_step(s, p, geo, f_other, fixed_neutral_pressure)
        else:
            current, previous = _inverse_step(s, p, geo, f_other, robust)
        if fixed_neutral_pressure:
            _update_neutral_pressure(s, p, geo, mode, current, previous)

        # Relaxation shrinks the step per iteration, so a relaxed loop needs a tighter step tolerance to land as close to the fixed point.
        converged = np.allclose(current, previous, **({**CONVERGENCE, "rtol": 1e-8} if robust else CONVERGENCE))
        if fixed_neutral_pressure or mode == "inverse":
            converged = converged and s.convergence_allowed

        # A NaN iterate (e.g. from NaN inputs) propagates to every later one, so stop early
        if converged or np.isnan(current).any():
            break

        _relax_or_mix(s, mode, fixed_neutral_pressure, it, robust, anderson_history, state_in)

    return _final_result(s, p, geo, mode, fixed_neutral_pressure, converged, bool(np.isnan(current).any()), it + 1)


def _mixing_state(s: _IterationState, mode: str, fixed_neutral_pressure: bool) -> np.ndarray:
    """The iterated state that Anderson mixing maps: (T_et, T_cc, T_sep, alpha_t, Z_eff,sep) forward, (T_sep, alpha_t, Z_eff,div, Z_eff,sep, c_z) inverse."""
    if mode == "forward":
        return np.array(
            [s.target_electron_temp, s.electron_temp_at_cc_interface, s.separatrix_electron_temp, s.alpha_t, s.separatrix_z_effective]
            + ([s.separatrix_electron_density] if fixed_neutral_pressure else [])
        )
    lagged_seed = s.seed_impurity_concentration if np.isfinite(s.seed_impurity_concentration) else 0.0
    return np.array(
        [s.separatrix_electron_temp, s.alpha_t, s.divertor_z_effective, s.separatrix_z_effective, lagged_seed]
        + ([s.separatrix_electron_density] if fixed_neutral_pressure else [])
    )


def _conduction_step(s: _IterationState, p: ModelInputs, geo: GeometryVariables, mode: str, clamp_negative_values: bool) -> None:
    """Heat-flux width, q_parallel, the per-leg heat conductivities and the conduction temperature ladder."""
    s.lambda_q = calc_lambda_q(s.separatrix_electron_temp, s.alpha_t, geo, p, clamp_alpha_t=clamp_negative_values)
    s.q_parallel = calc_q_parallel(s.lambda_q, geo, p)

    # Divertor Z_eff for the conductivity correction: the forward models recompute it from the
    # known impurity fraction; the inverse models carry it over from the end of the previous
    # iteration (starting from 1.0), since the impurity fraction is not yet known.
    if mode == "forward":
        s.divertor_z_effective = calc_z_effective_at_temperature(s.seed_impurity_concentration, s.divertor_entrance_electron_temp, p)
    if clamp_negative_values:
        s.divertor_z_effective = np.maximum(s.divertor_z_effective, 0.0)
    s.divertor_heat_conductivity_factor = calc_reduced_electron_heat_conductivity(s.divertor_z_effective)
    # Upstream (main-chamber) conduction uses the upstream Z_eff (enriched-reduced, evaluated at
    # the separatrix temperature) carried over from the previous iteration; the divertor leg uses
    # the divertor Z_eff.
    upstream_z_effective = np.maximum(s.separatrix_z_effective, 0.0) if clamp_negative_values else s.separatrix_z_effective
    s.upstream_heat_conductivity_factor = calc_reduced_electron_heat_conductivity(upstream_z_effective)

    s.divertor_entrance_electron_temp, s.separatrix_electron_temp = calc_temperature_at_xlgl_points(
        s.electron_temp_at_cc_interface,
        s.q_parallel,
        s.divertor_heat_conductivity_factor,
        s.upstream_heat_conductivity_factor,
        p,
    )


def _final_result(
    s: _IterationState,
    p: ModelInputs,
    geo: GeometryVariables,
    mode: str,
    fixed_neutral_pressure: bool,
    converged: bool,
    diverged: bool,
    iterations: int,
) -> SolverResult:
    """Apply the physicality gate and assemble the result from the last iterate."""
    # Physicality gate: reject a converged-but-unphysical fixed point (reported as all-NaN),
    # even when the fixed-point iteration "converges":
    #   - inverse: a negative impurity fraction (equivalently separatrix Z_eff < 1) means the measured
    #     target is unreachable with non-negative seeding.
    #   - forward: a negative target electron temperature is no physical target state.
    # Forward takes the impurity fraction as a non-negative input, so only the target-temperature
    # check applies there; the inverse solves are where the impurity fraction is solved for.
    if converged:
        status = SolverStatus.CONVERGED
        if mode == "inverse" and (s.seed_impurity_concentration < 0.0 or s.separatrix_z_effective < 1.0):
            converged = False
        elif mode == "forward" and s.target_electron_temp < 0.0:
            converged = False
        if not converged:
            status = SolverStatus.UNPHYSICAL
    else:
        status = SolverStatus.DIVERGED if diverged else SolverStatus.ITERATION_CAP

    if not fixed_neutral_pressure:
        s.post = calc_target_postprocessing(s.target_electron_temp, s.target_q_parallel, geo, p)

    result = SolverResult(
        seed_impurity_concentration=s.seed_impurity_concentration,
        target_electron_temp=s.target_electron_temp,
        separatrix_electron_density=s.separatrix_electron_density,
        separatrix_electron_temp=s.separatrix_electron_temp,
        alpha_t=s.alpha_t,
        q_parallel=s.q_parallel,
        separatrix_z_effective=s.separatrix_z_effective,
        target_electron_flux=s.post.target_electron_flux,
        target_neutral_pressure=s.post.target_neutral_pressure,
        heat_flux_perp_to_target=s.post.heat_flux_perp_to_target,
        SOL_momentum_loss_fraction=1.0 - (1.0 - s.losses.momentum) / p.pressure_broadening_factor,
        SOL_power_loss_fraction=s.SOL_power_loss_fraction,
        separatrix_total_pressure=s.separatrix_total_pressure,
        divertor_entrance_electron_temp=s.divertor_entrance_electron_temp,
        divertor_z_effective=s.divertor_z_effective,
        lambda_q=s.lambda_q,
        target_q_parallel=s.target_q_parallel,
        q_parallel_at_cc_interface=s.q_parallel_at_cc_interface,
        converged=converged,
        status=status,
        iterations=iterations,
    )
    return result if converged else _as_failure(result, status)


def _forward_step(
    s: _IterationState, p: ModelInputs, geo: GeometryVariables, f_other: float, fixed_neutral_pressure: bool
) -> tuple[list, list]:
    """Forward update from the known impurity fraction: alpha_t, the cc-interface heat flux and the target temperature; returns (current, previous)."""
    qu = s.q_parallel
    b_q = p.heat_flux_broadening_factor
    b_pres = p.pressure_broadening_factor
    f_enrich = p.divertor_enrichment_factor
    seed_impurity_concentration = s.seed_impurity_concentration
    separatrix_electron_density = s.separatrix_electron_density
    separatrix_electron_temp = s.separatrix_electron_temp
    divertor_entrance_electron_temp = s.divertor_entrance_electron_temp

    # Upstream (main-chamber) Z_eff: the impurity concentration above the X-point is reduced
    # to c_z / f_enrich, for all species (seed and fixed). Unlike the divertor Z_eff above.
    s.separatrix_z_effective = calc_z_effective_at_temperature(
        seed_impurity_concentration, separatrix_electron_temp, p, enrichment_factor=f_enrich
    )
    s.alpha_t = calc_alpha_t(
        separatrix_electron_density=separatrix_electron_density * n20_to_m3,
        separatrix_electron_temp=separatrix_electron_temp,
        cylindrical_safety_factor=geo.cylindrical_safety_factor,
        major_radius=p.major_radius,
        average_ion_mass=p.average_ion_mass,
        z_effective=s.separatrix_z_effective,
    )

    # Calculate the power loss due to impurities: all concentrations are known, so the
    # heat flux at the cc-interface follows from the power balance with the seed
    # impurities folded into the fixed-concentration radiation term.
    L = calc_lengyel_integrals(s.electron_temp_at_cc_interface, divertor_entrance_electron_temp, separatrix_electron_temp, p)
    Lint_cc_div = seed_impurity_concentration * L.Ls_cc_div + L.Lf_cc_div
    Lint_div_u = seed_impurity_concentration * L.Ls_div_u + L.Lf_div_u

    k_base = 2.0 * separatrix_electron_density**2 * separatrix_electron_temp**2
    # Magnetic-flux-expansion correction (Moulton 2021 t_B); inert at the default field ratios.
    tB = calc_tB(
        qu,
        k_base,
        s.upstream_heat_conductivity_factor,
        Lint_div_u,
        f_enrich,
        p.toroidal_flux_expansion,
        p.flux_expansion_upstream_to_xpoint,
        assume_point_heat_source_for_divertor=p.assume_point_heat_source_for_divertor,
        assume_point_heat_source_for_main_chamber=p.assume_point_heat_source_for_main_chamber,
    )
    # Generalized forward power balance: divertor integral weighted b_q^2/b_pres^2, main by 1/f_enrich;
    # each integral carries its own region's heat-conductivity factor (divertor vs upstream Z_eff).
    # The +2 t_B term adds the radiation released by the field-strength variation along the legs.
    qcc_squared = (
        qu**2
        + 2.0 * tB
        - k_base
        * (
            s.divertor_heat_conductivity_factor * b_q**2 / b_pres**2 * Lint_cc_div
            + s.upstream_heat_conductivity_factor * Lint_div_u / f_enrich
        )
    ) / b_q**2
    if qcc_squared < 0:
        s.convergence_allowed = False
        qcc_squared = 0.0
    s.q_parallel_at_cc_interface = np.sqrt(qcc_squared)

    s.separatrix_total_pressure = calc_separatrix_total_pressure_from_upstream_state(
        separatrix_electron_density, separatrix_electron_temp, p
    )
    target_electron_temp_basic = calc_target_electron_temp_basic(qu, s.separatrix_total_pressure, p)

    losses = s.losses = calc_cc_losses(s.target_electron_temp)
    # q_t = (1 - f_pow,c) q_cc: cc and the target share one field strength. f_SOL is referenced upstream, so it carries TFE and stays
    # flux-expansion free.
    s.target_q_parallel = (1.0 - losses.power) * s.q_parallel_at_cc_interface
    s.SOL_power_loss_fraction = 1.0 - s.target_q_parallel * p.toroidal_flux_expansion / qu
    # b_pres enhances the total (upstream-referenced) momentum loss: (1 - f_mom) = (1 - f_mom,c) / b_pres.
    # On the divergent branch (deep detachment, no fixed-neutral-pressure guard to clamp the target temperature)
    # both the target heat flux and the momentum-loss complement go to zero, so this is a 0/0 ->
    # nan. The nan correctly flags non-convergence (allclose then fails), so silence the expected
    # invalid-value warning rather than alter the result. Convergent cases keep both terms finite.
    with np.errstate(divide="ignore", invalid="ignore"):
        f_vol_loss = (1.0 - s.SOL_power_loss_fraction) ** 2 / ((1.0 - losses.momentum) / b_pres) ** 2

    s.target_electron_temp = target_electron_temp_basic * f_vol_loss * f_other
    if fixed_neutral_pressure and s.target_electron_temp <= 0:
        s.convergence_allowed = False
        s.target_electron_temp = 0.01

    s.electron_temp_at_cc_interface = calc_cc_interface_temp(s.target_electron_temp, losses)

    current = [
        s.alpha_t,
        s.target_electron_temp,
        divertor_entrance_electron_temp,
        separatrix_electron_temp,
        s.q_parallel_at_cc_interface,
    ]
    previous = [
        s.prev_alpha_t,
        s.prev_target_electron_temp,
        s.prev_divertor_entrance_electron_temp,
        s.prev_separatrix_electron_temp,
        s.prev_q_parallel_at_cc_interface,
    ]
    return current, previous


def _inverse_step(s: _IterationState, p: ModelInputs, geo: GeometryVariables, f_other: float, robust: bool) -> tuple[list, list]:
    """Inverse update at the fixed target temperature: the required impurity fraction, Z_eff and alpha_t; returns (current, previous)."""
    qu = s.q_parallel
    b_q = p.heat_flux_broadening_factor
    b_pres = p.pressure_broadening_factor
    f_enrich = p.divertor_enrichment_factor
    losses = s.losses
    separatrix_electron_density = s.separatrix_electron_density
    separatrix_electron_temp = s.separatrix_electron_temp
    divertor_heat_conductivity_factor = s.divertor_heat_conductivity_factor
    upstream_heat_conductivity_factor = s.upstream_heat_conductivity_factor

    s.separatrix_total_pressure = calc_separatrix_total_pressure_from_upstream_state(
        separatrix_electron_density, separatrix_electron_temp, p
    )
    target_electron_temp_basic = calc_target_electron_temp_basic(qu, s.separatrix_total_pressure, p)

    # b_pres enhances the total (upstream-referenced) momentum loss: (1 - f_mom) = (1 - f_mom,c) / b_pres
    s.SOL_power_loss_fraction = 1.0 - np.sqrt(
        s.target_electron_temp / target_electron_temp_basic * ((1.0 - losses.momentum) / b_pres) ** 2 / f_other
    )
    # f_SOL is flux-expansion free, so q_t carries B_t/B_u = 1/TFE; q_cc = q_t / (1 - f_pow,c), as cc and the target share one field strength.
    s.target_q_parallel = qu * (1.0 - s.SOL_power_loss_fraction) / p.toroidal_flux_expansion  # W/m^2
    s.q_parallel_at_cc_interface = s.target_q_parallel / (1.0 - losses.power)

    L = calc_lengyel_integrals(s.electron_temp_at_cc_interface, s.divertor_entrance_electron_temp, separatrix_electron_temp, p)
    qcc = s.q_parallel_at_cc_interface
    k_base = 2.0 * separatrix_electron_density**2 * separatrix_electron_temp**2

    # Reformulated Lengyel solve (combining equations 40 and 43 of Body, Kallenbach and
    # Eich, NF 2025): the seed-impurity concentration multiplier follows directly from
    # the power balance, without the intermediate divertor-entrance heat flux q_div.
    # D_seed, D_fixed: kappa_e0 D_s, kappa_e0 D_f of docs/derivations/mixed_impurities.md. The divertor integral is
    # weighted by b_q^2/b_pres^2, the main-chamber one by 1/f_enrich, each with its own region's conductivity.
    D_seed = (
        divertor_heat_conductivity_factor * b_q**2 / b_pres**2 * L.Ls_cc_div + upstream_heat_conductivity_factor * L.Ls_div_u / f_enrich
    )
    D_fixed = (
        divertor_heat_conductivity_factor * b_q**2 / b_pres**2 * L.Lf_cc_div + upstream_heat_conductivity_factor * L.Lf_div_u / f_enrich
    )

    # Magnetic-flux-expansion correction (Moulton 2021 t_B), inert at the default field ratios.
    # The div->u radiation integral is weighted by the previous iterate's impurity fraction
    # (lagged, like the upstream Z_eff) so the direct c_z solve stays explicit; nan-safe at
    # the first iteration.
    cz_lag = s.seed_impurity_concentration if np.isfinite(s.seed_impurity_concentration) else 0.0
    tB = calc_tB(
        qu,
        k_base,
        upstream_heat_conductivity_factor,
        cz_lag * L.Ls_div_u + L.Lf_div_u,
        f_enrich,
        p.toroidal_flux_expansion,
        p.flux_expansion_upstream_to_xpoint,
        assume_point_heat_source_for_divertor=p.assume_point_heat_source_for_divertor,
        assume_point_heat_source_for_main_chamber=p.assume_point_heat_source_for_main_chamber,
    )

    if np.isclose(D_seed, 0.0):
        s.convergence_allowed = False
        s.seed_impurity_concentration = 0.0
    else:
        # +2 t_B adds the radiation released by the field-strength variation along the legs.
        s.seed_impurity_concentration = (qu**2 - b_q**2 * qcc**2 + 2.0 * tB) / (k_base * D_seed) - D_fixed / D_seed

    # The divertor Z_eff sets the heat conductivity of the next iteration
    z_seed_impurity_concentration = max(s.seed_impurity_concentration, 0.0) if robust else s.seed_impurity_concentration
    s.divertor_z_effective = calc_z_effective_at_temperature(z_seed_impurity_concentration, s.divertor_entrance_electron_temp, p)

    # Upstream (main-chamber) Z_eff for alpha_t: the impurity concentration above the X-point is reduced
    # to c_z / f_enrich, for all species (seed and fixed). Unlike the divertor Z_eff above.
    s.separatrix_z_effective = calc_z_effective_at_temperature(
        z_seed_impurity_concentration, separatrix_electron_temp, p, enrichment_factor=f_enrich
    )
    s.alpha_t = calc_alpha_t(
        separatrix_electron_density=separatrix_electron_density * n20_to_m3,
        separatrix_electron_temp=separatrix_electron_temp,
        cylindrical_safety_factor=geo.cylindrical_safety_factor,
        major_radius=p.major_radius,
        average_ion_mass=p.average_ion_mass,
        z_effective=s.separatrix_z_effective,
    )

    current = [s.alpha_t, s.seed_impurity_concentration, separatrix_electron_temp]
    previous = [s.prev_alpha_t, s.prev_seed_impurity_concentration, s.prev_separatrix_electron_temp]
    return current, previous


def _update_neutral_pressure(s: _IterationState, p: ModelInputs, geo: GeometryVariables, mode: str, current: list, previous: list) -> None:
    """Fixed neutral pressure: post-process inside the loop, so the computed neutral pressure drives the density update."""
    s.post = calc_target_postprocessing(s.target_electron_temp, s.target_q_parallel, geo, p)
    neutral_pressure_ratio = s.post.target_neutral_pressure / p.require("required_target_neutral_pressure")
    if np.isfinite(neutral_pressure_ratio) and neutral_pressure_ratio > 0:
        s.new_separatrix_electron_density = s.separatrix_electron_density / neutral_pressure_ratio
    else:
        # A collapsed neutral pressure (q_cc clamped to 0) has no density solution: hold the density and block convergence instead of dividing by zero.
        s.convergence_allowed = False
        s.new_separatrix_electron_density = s.separatrix_electron_density
    if mode == "inverse":
        # The inverse fixed-neutral-pressure model updates the density immediately and without relaxation
        s.separatrix_electron_density = s.new_separatrix_electron_density
    current.append(s.post.target_neutral_pressure)
    previous.append(p.required_target_neutral_pressure)


def _relax_or_mix(
    s: _IterationState,
    mode: str,
    fixed_neutral_pressure: bool,
    it: int,
    robust: bool,
    anderson_history: list,
    state_in: np.ndarray | None,
) -> None:
    """Blend the new iterate with the previous one, then store it as the previous iterate.

    ``state_in`` is the Anderson input state of this iteration, or None for a loop without mixing.
    """
    if mode == "forward":
        if it > 0 and state_in is None:
            s.q_parallel_at_cc_interface = relax(s.q_parallel_at_cc_interface, s.prev_q_parallel_at_cc_interface)
            s.target_electron_temp = relax(s.target_electron_temp, s.prev_target_electron_temp)
            s.divertor_entrance_electron_temp = relax(s.divertor_entrance_electron_temp, s.prev_divertor_entrance_electron_temp)
            s.separatrix_electron_temp = relax(s.separatrix_electron_temp, s.prev_separatrix_electron_temp)
            s.alpha_t = relax(s.alpha_t, s.prev_alpha_t)
            if fixed_neutral_pressure:
                # Argument order swapped: relaxes the density by 0.6 towards the new value.
                s.separatrix_electron_density = relax(s.separatrix_electron_density, s.new_separatrix_electron_density)
        if state_in is not None:
            state_out = np.array(
                [s.target_electron_temp, s.electron_temp_at_cc_interface, s.separatrix_electron_temp, s.alpha_t, s.separatrix_z_effective]
                + ([s.new_separatrix_electron_density] if fixed_neutral_pressure else [])
            )
            mixed = anderson_step(anderson_history, state_in, state_out)
            s.target_electron_temp, s.electron_temp_at_cc_interface, s.separatrix_electron_temp, s.alpha_t, s.separatrix_z_effective = (
                mixed[:5]
            )
            if fixed_neutral_pressure:
                s.separatrix_electron_density = mixed[5]
        s.prev_q_parallel_at_cc_interface = s.q_parallel_at_cc_interface
        s.prev_target_electron_temp = s.target_electron_temp
        s.prev_divertor_entrance_electron_temp = s.divertor_entrance_electron_temp
    else:
        if state_in is not None:  # only with a fixed neutral pressure
            state_out = _mixing_state(s, mode, fixed_neutral_pressure)
            (
                s.separatrix_electron_temp,
                s.alpha_t,
                s.divertor_z_effective,
                s.separatrix_z_effective,
                s.seed_impurity_concentration,
                s.separatrix_electron_density,
            ) = anderson_step_linear(anderson_history, state_in, state_out, INVERSE_ANDERSON_SCALES_FNP)
        elif robust and it > 0:
            f = ROBUST_RELAXATION_FACTOR
            s.alpha_t = relax(s.alpha_t, s.prev_alpha_t, f)
            s.divertor_z_effective = relax(s.divertor_z_effective, s.prev_divertor_z_effective, f)
            s.separatrix_z_effective = relax(s.separatrix_z_effective, s.prev_separatrix_z_effective, f)
            s.seed_impurity_concentration = relax(s.seed_impurity_concentration, s.prev_seed_impurity_concentration, f)
        s.prev_divertor_z_effective = s.divertor_z_effective
        s.prev_separatrix_z_effective = s.separatrix_z_effective
        s.prev_seed_impurity_concentration = s.seed_impurity_concentration
    s.prev_separatrix_electron_temp = s.separatrix_electron_temp
    s.prev_alpha_t = s.alpha_t
    s.convergence_allowed = True


def _nan_outputs() -> dict[str, float]:
    return {f.name: np.nan for f in fields(SolverResult) if f.name not in ("converged", "status", "iterations")}


def _as_failure(result: SolverResult, status: SolverStatus) -> SolverResult:
    """NaN for every physics output (the last iterate is cap- and trajectory-sensitive), keeping converged=False, the status and the iterations."""
    return replace(result, **_nan_outputs(), converged=False, status=status)
