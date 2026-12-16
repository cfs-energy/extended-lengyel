"""Behaviour of the iterative solver that is easy to get wrong: roots, failures, and the impurity-free limit."""

from dataclasses import replace

import cfspopcon
import numpy as np
import pytest
from cfspopcon.formulas.scrape_off_layer.two_point_model.target_electron_temp import (
    calc_f_other_target_electron_temp,
    calc_f_vol_loss_target_electron_temp,
    calc_target_electron_temp,
    calc_target_electron_temp_basic,
)
from cfspopcon.named_options import AtomicSpecies
from cfspopcon.unit_handling import magnitude_in_units, ureg

from regression_common import TIGHT_ODE

from extended_lengyel.atomic_data.interpolators import MeanChargeInterpolator, RadiationIntegralInterpolator
from extended_lengyel.atomic_data.mavrin import read_mavrin_data
from extended_lengyel.initialize import calc_target_neutral_pressure
from extended_lengyel.iterative_solver import (
    anderson,
    physics,
    run_forward_extended_lengyel_model,
    run_forward_extended_lengyel_model_all_roots,
    run_forward_extended_lengyel_model_with_fixed_neutral_pressure,
    run_inverse_extended_lengyel_model,
    run_inverse_extended_lengyel_model_with_fixed_neutral_pressure,
    solver,
)
from extended_lengyel.iterative_solver import forward_roots
from extended_lengyel.spatial_lengyel_model import integrate_spatial_lengyel, radiation_integral_radiated_power_coefficient
from extended_lengyel.iterative_solver.inverse_root import solve_inverse_steady_state_at_target
from extended_lengyel.iterative_solver.status import SolverFailure, SolverStatus


@pytest.fixture(autouse=True)
def _quiet_nan_paths():
    """NaN failure paths are expected; keep them from raising under the error filter."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        yield


def test_forward_and_inverse_round_trip(base_kwargs):
    """A forward solve, then an inverse solve at its target temperature, returns the impurity fraction that was supplied."""
    supplied = 0.038
    target_electron_temp, *_ = run_forward_extended_lengyel_model(
        **base_kwargs, seed_impurity_concentration=supplied * ureg.dimensionless, separatrix_electron_density=3.3 * ureg.n19
    )
    seed_impurity_concentration, *_, converged = run_inverse_extended_lengyel_model(
        **base_kwargs, target_electron_temp=target_electron_temp, separatrix_electron_density=3.3 * ureg.n19
    )
    assert converged
    assert float(magnitude_in_units(seed_impurity_concentration, ureg.dimensionless)) == pytest.approx(supplied, rel=1e-3)


def test_fixed_neutral_pressure_round_trip(base_kwargs):
    """The same round trip with the neutral pressure fixed instead of the separatrix density."""
    supplied = 0.02
    pressure = 1.5 * ureg.Pa
    target_electron_temp, separatrix_electron_density, *_ = run_forward_extended_lengyel_model_with_fixed_neutral_pressure(
        **base_kwargs, seed_impurity_concentration=supplied * ureg.dimensionless, target_neutral_pressure=pressure
    )
    seed_impurity_concentration, density, *_ = run_inverse_extended_lengyel_model_with_fixed_neutral_pressure(
        **base_kwargs, target_electron_temp=target_electron_temp, target_neutral_pressure=pressure
    )
    assert float(magnitude_in_units(seed_impurity_concentration, ureg.dimensionless)) == pytest.approx(supplied, rel=1e-3)
    assert float(magnitude_in_units(density, ureg.m**-3)) == pytest.approx(
        float(magnitude_in_units(separatrix_electron_density, ureg.m**-3)), rel=1e-3
    )


def test_zero_impurity_target_matches_the_two_point_model(base_inputs):
    """With no impurities, the target temperature is cfspopcon's two-point value at the cc loss fractions."""
    no_impurities = replace(
        base_inputs,
        seed_impurity_concentration=0.0,
        fixed_impurity_radiation_integral=RadiationIntegralInterpolator.empty(),
        fixed_impurity_mean_charge=MeanChargeInterpolator.empty(),
    )
    result = solver.run_extended_lengyel_solver(no_impurities, "forward", False)
    assert result.converged
    basic = calc_target_electron_temp_basic(
        average_ion_mass=no_impurities.average_ion_mass * ureg.amu,
        q_parallel=result.q_parallel * ureg.W / ureg.m**2,
        upstream_total_pressure=result.separatrix_total_pressure * ureg.Pa,
        sheath_heat_transmission_factor=no_impurities.sheath_heat_transmission_factor,
    )
    corrected = calc_target_electron_temp(
        basic,
        calc_f_vol_loss_target_electron_temp(result.SOL_power_loss_fraction, result.SOL_momentum_loss_fraction),
        calc_f_other_target_electron_temp(
            no_impurities.target_ratio_of_ion_to_electron_temp,
            no_impurities.target_ratio_of_electron_to_ion_density,
            no_impurities.target_mach_number,
            no_impurities.toroidal_flux_expansion,
        ),
    )
    assert result.target_electron_temp == pytest.approx(float(magnitude_in_units(corrected, ureg.eV)), rel=1e-3)


def test_target_neutral_pressure_matches_the_cfspopcon_factor(base_inputs):
    """The solver's closed-form neutral-flux factor equals cfspopcon's, as used by initialize.calc_target_neutral_pressure."""
    p = replace(base_inputs, average_ion_mass=2.0, wall_temperature=300.0)
    geo = physics.calc_flux_tube_geometry(p)
    solver_side = physics.calc_target_postprocessing(5.0, 3.0e8, geo, p)
    factor = cfspopcon.registry["calc_neutral_flux_density_factor"].run(
        average_ion_mass=2.0 * ureg.amu,
        ratio_of_molecular_to_ion_mass=p.ratio_of_molecular_to_ion_mass,
        wall_temperature=300.0 * ureg.K,
    )["neutral_flux_density_factor"]
    pressure = calc_target_neutral_pressure(
        solver_side.target_electron_flux * ureg.m**-2 / ureg.s, geo.parallel_to_perp_factor * ureg.dimensionless, factor
    )
    assert float(magnitude_in_units(pressure, ureg.Pa)) == pytest.approx(solver_side.target_neutral_pressure, rel=1e-12)


def test_coldest_and_hot_roots_differ(base_inputs):
    """Somewhere in an impurity scan at broadening 1.5 and density 3.3e19, the coldest attractor and the hot root separate.

    Scanned rather than pinned: the bistable window is only a few tenths of a percent wide, so a single point is fragile.
    """
    base = replace(base_inputs, separatrix_electron_density=0.33, pressure_broadening_factor=1.5)
    separated = []
    for seed_impurity_concentration in np.arange(0.050, 0.0705, 0.001):
        cold = replace(base, seed_impurity_concentration=seed_impurity_concentration, root_branch="coldest")
        cold_result = solver.run_extended_lengyel_solver(cold, "forward", False)
        hot_result = solver.run_extended_lengyel_solver(replace(cold, root_branch="hot"), "forward", False)
        if cold_result.converged and hot_result.converged:
            separated.append(hot_result.target_electron_temp > 2.0 * cold_result.target_electron_temp)
    assert any(separated)


def test_an_unstable_root_reached_by_the_hot_path_is_unphysical(base_inputs, monkeypatch):
    """A loop that converges onto the middle root of three is on an unstable root: the hot path reports UNPHYSICAL, not CONVERGED."""
    case = replace(base_inputs, separatrix_electron_density=0.33, pressure_broadening_factor=1.5, seed_impurity_concentration=0.058)
    roots = forward_roots.find_forward_roots(case)
    assert len(roots) == 3
    at_unstable_root = forward_roots.solve_forward_at_root(case, roots[1])
    assert at_unstable_root.converged
    monkeypatch.setattr(solver, "_iterate", lambda *args, **kwargs: at_unstable_root)

    result = solver._solve_forward_hot(case)

    assert result.status == SolverStatus.UNPHYSICAL
    assert not result.converged


def test_anderson_recovers_an_inverse_the_plain_loop_misses(base_kwargs):
    """At 40 eV and 0.5 Pa the plain loop fails; Anderson mixing converges, and the forward model returns that temperature."""
    seed_impurity_concentration, *_, status, _, converged = run_inverse_extended_lengyel_model_with_fixed_neutral_pressure(
        **base_kwargs, target_electron_temp=40.0 * ureg.eV, target_neutral_pressure=0.5 * ureg.Pa
    )
    assert converged
    assert int(status) == int(SolverStatus.CONVERGED)
    target_electron_temp, *_ = run_forward_extended_lengyel_model_with_fixed_neutral_pressure(
        **base_kwargs, seed_impurity_concentration=seed_impurity_concentration, target_neutral_pressure=0.5 * ureg.Pa
    )
    assert float(magnitude_in_units(target_electron_temp, ureg.eV)) == pytest.approx(40.0, rel=1e-3)


def test_anderson_recovers_a_fixed_pressure_forward_solve(base_kwargs):
    """At 0.45% impurity and 2.6 Pa the plain forward loop hits the cap; Anderson converges and the inverse model returns 0.45%.

    The window where the plain loop fails is narrow (a 5% pressure change closes it), so retune here if the physics moves.
    """
    target_electron_temp, *_ = run_forward_extended_lengyel_model_with_fixed_neutral_pressure(
        **base_kwargs, seed_impurity_concentration=0.0045 * ureg.dimensionless, target_neutral_pressure=2.6 * ureg.Pa
    )
    seed_impurity_concentration, *_, converged = run_inverse_extended_lengyel_model_with_fixed_neutral_pressure(
        **base_kwargs, target_electron_temp=target_electron_temp, target_neutral_pressure=2.6 * ureg.Pa
    )
    assert converged
    assert float(magnitude_in_units(seed_impurity_concentration, ureg.dimensionless)) == pytest.approx(0.0045, rel=1e-3)


def test_zero_iterations_reports_the_cap(base_kwargs):
    """maximum_iterations=0 runs no loop and reports ITERATION_CAP with zero iterations."""
    *_, status, iterations, converged = run_forward_extended_lengyel_model(
        **dict(base_kwargs, maximum_iterations=0),
        seed_impurity_concentration=0.038 * ureg.dimensionless,
        separatrix_electron_density=3.3 * ureg.n19,
    )
    assert not converged
    assert int(status) == int(SolverStatus.ITERATION_CAP)
    assert int(iterations) == 0


def test_a_fractional_iteration_cap_is_rejected(base_kwargs):
    """A non-integer maximum_iterations, such as YAML 1e3 read as a float that is not whole, raises ValueError."""
    with pytest.raises(ValueError, match="maximum_iterations"):
        run_forward_extended_lengyel_model(
            **dict(base_kwargs, maximum_iterations=1.5),
            seed_impurity_concentration=0.038 * ureg.dimensionless,
            separatrix_electron_density=3.3 * ureg.n19,
        )


def test_raise_on_failure_raises_the_status(base_inputs):
    """raise_on_failure turns a NO_ROOT result into SolverFailure carrying that status."""
    case = replace(
        base_inputs,
        seed_impurity_concentration=0.075,
        separatrix_electron_density=0.33,
        pressure_broadening_factor=1.0,
        raise_on_failure=True,
    )
    with pytest.raises(SolverFailure) as excinfo:
        solver.run_extended_lengyel_solver(case, "forward", False)
    assert excinfo.value.status is SolverStatus.NO_ROOT


@pytest.mark.parametrize(
    ("broadening", "field_ratio", "tolerance"),
    [(3.0, 1.5, 0.02), (3.0, 2.0, 0.02), (1.0, 1.5, 0.03), (1.0, 2.0, 0.11)],
)
def test_flux_expansion_matches_the_spatial_reference(base_inputs, broadening, field_ratio, tolerance):
    """calc_tB with 4% nitrogen meets the accuracy stated in docs/derivations/flux_expansion.md against the ODE reference."""
    concentration, density, temperature = 0.04, 3.0e20, 6.0
    nitrogen = RadiationIntegralInterpolator.from_list([AtomicSpecies.Nitrogen], [1.0], read_mavrin_data())
    kappa = physics.calc_reduced_electron_heat_conductivity(1.0)
    xpoint_ratio = 1.0 + (field_ratio - 1.0) * 15.0 / 20.0
    reference = integrate_spatial_lengyel(
        electron_density_at_cc_interface=density,
        electron_temp_at_cc_interface=temperature,
        q_parallel_at_cc_interface=5.0e7,
        radiated_power_coefficient=radiation_integral_radiated_power_coefficient(
            nitrogen, RadiationIntegralInterpolator.empty(), concentration
        ),
        divertor_heat_conductivity_factor=kappa,
        upstream_heat_conductivity_factor=kappa,
        heat_flux_broadening_factor=broadening,
        s_parallel_at_cc_interface=0.0,
        divertor_parallel_length=5.0,
        parallel_connection_length=20.0,
        toroidal_flux_expansion=1.0 / field_ratio,
        flux_expansion_upstream_to_xpoint=1.0 / xpoint_ratio,
        **TIGHT_ODE,
    )
    integrals = physics.calc_lengyel_integrals(
        temperature,
        reference.divertor_entrance_electron_temp,
        reference.separatrix_electron_temp,
        replace(base_inputs, seed_impurity_concentration=concentration, seed_impurity_radiation_integral=nitrogen),
    )
    correction = physics.calc_tB(
        reference.q_parallel,
        2.0 * (density / 1e20 * temperature) ** 2,
        kappa,
        concentration * integrals.Ls_div_u,
        1.0,
        1.0 / field_ratio,
        1.0 / xpoint_ratio,
    )
    assert correction == pytest.approx(broadening**2 * reference.tB_cc_div + reference.tB_div_u, rel=tolerance)


def test_uniform_heat_entry_uses_half_the_point_source_increment(base_inputs):
    """Uniform entry is a 7/4 conduction integral, half the 7/2 point-source increment in T to the 7/2."""
    temperature, heat_flux, kappa = 6.0, 3.0e8, 2.0e3
    point = physics.calc_temperature_at_xlgl_points(temperature, heat_flux, kappa, kappa, base_inputs)
    uniform = physics.calc_temperature_at_xlgl_points(
        temperature,
        heat_flux,
        kappa,
        kappa,
        replace(base_inputs, assume_point_heat_source_for_divertor=False, assume_point_heat_source_for_main_chamber=False),
    )
    point_increment = point[0] ** 3.5 - temperature**3.5
    uniform_increment = uniform[0] ** 3.5 - temperature**3.5
    assert uniform_increment == pytest.approx(0.5 * point_increment, rel=1e-6)


def test_spatial_lengyel_exact_flux_expansion_and_heat_entry():
    """Without radiation, uniform entry drains q to zero at the far end and a uniform field has no t_B."""
    kwargs = dict(
        electron_density_at_cc_interface=3.0e20,
        electron_temp_at_cc_interface=6.0,
        q_parallel_at_cc_interface=5.0e7,
        radiated_power_coefficient=lambda _n, _t: 0.0,
        divertor_heat_conductivity_factor=2.0e3,
        upstream_heat_conductivity_factor=2.0e3,
        heat_flux_broadening_factor=1.0,
        s_parallel_at_cc_interface=0.0,
        divertor_parallel_length=5.0,
        parallel_connection_length=20.0,
        **TIGHT_ODE,
    )
    uniform_field = integrate_spatial_lengyel(**kwargs, assume_point_heat_source_for_main_chamber=False)
    assert uniform_field.converged
    assert uniform_field.q_parallel == pytest.approx(0.0, abs=1e-6 * 5.0e7)
    assert uniform_field.tB_cc_div == 0.0
    expanded = integrate_spatial_lengyel(**kwargs, toroidal_flux_expansion=1.0 / 1.5)
    assert expanded.converged
    assert expanded.tB_cc_div > 0.0


@pytest.mark.parametrize(("residual", "expected_converged"), [(-1.0, True), (-1.0e3, False)])
def test_spatial_lengyel_tolerates_roundoff_around_a_drained_flux(monkeypatch, residual, expected_converged):
    """A drained leg may end with a tiny negative q from roundoff; a genuinely negative q is non-convergence."""
    from extended_lengyel.spatial_lengyel_model import spatial_lengyel_integration as integration

    real_solve_ivp = integration.solve_ivp

    def solve_with_q_residual(*args, **kwargs):
        result = real_solve_ivp(*args, **kwargs)
        result.y[0, -1] = residual
        return result

    monkeypatch.setattr(integration, "solve_ivp", solve_with_q_residual)
    result = integrate_spatial_lengyel(
        electron_density_at_cc_interface=3.0e20,
        electron_temp_at_cc_interface=6.0,
        q_parallel_at_cc_interface=5.0e7,
        radiated_power_coefficient=lambda _n, _t: 0.0,
        divertor_heat_conductivity_factor=2.0e3,
        upstream_heat_conductivity_factor=2.0e3,
        heat_flux_broadening_factor=1.0,
        s_parallel_at_cc_interface=0.0,
        divertor_parallel_length=5.0,
        parallel_connection_length=20.0,
        assume_point_heat_source_for_main_chamber=False,
        **TIGHT_ODE,
    )
    assert result.converged is expected_converged


def _inverse_case(base_inputs, target_electron_temp, density, broadening=1.0, power_scale=1.0, **overrides):
    return replace(
        base_inputs,
        target_electron_temp=target_electron_temp,
        separatrix_electron_density=density,
        pressure_broadening_factor=broadening,
        power_crossing_separatrix=base_inputs.power_crossing_separatrix * power_scale,
        **overrides,
    )


@pytest.mark.parametrize(
    ("target_electron_temp", "density", "broadening"),
    [(20.0, 0.1, 1.0), (50.0, 0.2, 1.5), (50.0, 0.1, 1.5), (80.0, 0.1, 1.0)],
)
def test_inverse_at_a_hot_target_finds_a_forward_root(base_inputs, target_electron_temp, density, broadening):
    """Hot targets defeat the plain inverse loop; the fallback chain must still return an impurity fraction whose forward balance has a root at the target."""
    case = _inverse_case(base_inputs, target_electron_temp, density, broadening)
    result = solver.run_extended_lengyel_solver(case, "inverse", False)
    assert result.converged
    assert result.seed_impurity_concentration > 0
    roots = forward_roots.find_forward_roots(replace(case, seed_impurity_concentration=result.seed_impurity_concentration))
    assert min(abs(root - target_electron_temp) for root in roots) < 1e-3 * target_electron_temp


@pytest.mark.parametrize(
    ("target_electron_temp", "density", "power_scale"),
    [(160.0, 0.1, 1.0), (8.0, 0.6, 1.0), (1.0, 2.0, 0.5)],
)
def test_inverse_with_no_physical_impurity_fraction_fails_with_nan(base_inputs, target_electron_temp, density, power_scale):
    """A target no non-negative impurity fraction can reach is a non-converged UNPHYSICAL or NO_ROOT result with NaN outputs, never a number."""
    result = solver.run_extended_lengyel_solver(
        _inverse_case(base_inputs, target_electron_temp, density, power_scale=power_scale), "inverse", False
    )
    assert not result.converged
    assert result.status in (SolverStatus.UNPHYSICAL, SolverStatus.NO_ROOT)
    assert np.isnan(result.seed_impurity_concentration)


@pytest.mark.parametrize(("power_scale", "target_electron_temp"), [(0.5, 1.0), (0.3, 3.0)])
def test_inverse_with_no_root_in_the_bracket_has_the_same_label_on_both_paths(base_inputs, power_scale, target_electron_temp):
    """The full inverse solve and the bracketed steady-state solve both report NO_ROOT where the balance has no root, not UNPHYSICAL from the loop's own iterate."""
    case = _inverse_case(base_inputs, target_electron_temp, 2.0, power_scale=power_scale)
    assert solve_inverse_steady_state_at_target(case) is SolverStatus.NO_ROOT
    result = solver.run_extended_lengyel_solver(case, "inverse", False)
    assert result.status is SolverStatus.NO_ROOT
    assert not result.converged
    assert np.isnan(result.seed_impurity_concentration)


def test_inverse_iteration_cap_is_reported_on_the_fallback_path(base_inputs):
    """A target that needs the fallback chain, with no iterations allowed, reports ITERATION_CAP rather than a stale result."""
    result = solver.run_extended_lengyel_solver(_inverse_case(base_inputs, 20.0, 0.1, maximum_iterations=0), "inverse", False)
    assert not result.converged
    assert result.status is SolverStatus.ITERATION_CAP


def test_plain_loop_agrees_with_the_default_forward_solve(base_inputs):
    """use_anderson_acceleration=False runs the plain loop alone and lands on the same steady state."""
    case = replace(base_inputs, seed_impurity_concentration=0.038, separatrix_electron_density=0.33)
    default = solver.run_extended_lengyel_solver(case, "forward", False)
    plain = solver.run_extended_lengyel_solver(replace(case, use_anderson_acceleration=False), "forward", False)
    assert default.converged
    assert plain.converged
    assert plain.target_electron_temp == pytest.approx(default.target_electron_temp, rel=1e-3)


def test_an_unknown_root_branch_is_rejected(base_inputs):
    """A misspelled root_branch raises instead of silently picking a branch."""
    with pytest.raises(ValueError, match="root_branch"):
        solver.run_extended_lengyel_solver(replace(base_inputs, root_branch="warm"), "forward", False)


def test_all_roots_are_returned_coldest_first_and_padded(base_kwargs):
    """Three coexisting roots come back ascending in temperature with the count; with none, the slots are NaN and NO_ROOT, and raise_on_failure raises."""
    kwargs = dict(base_kwargs, pressure_broadening_factor=1.5 * ureg.dimensionless)
    temps, *_, status, _iterations, root_count, converged = run_forward_extended_lengyel_model_all_roots(
        **kwargs, seed_impurity_concentration=0.058 * ureg.dimensionless, separatrix_electron_density=3.3 * ureg.n19
    )
    temps = np.asarray(magnitude_in_units(temps, ureg.eV))
    assert int(root_count) == 3
    assert len(temps) == forward_roots.MAX_ROOT_BRANCHES
    assert np.all(np.diff(temps[:3]) > 0)
    assert np.all(np.isnan(temps[3:]))
    assert list(np.asarray(converged)) == [True] * 3 + [False]
    assert int(np.asarray(status)[3]) == int(SolverStatus.NO_ROOT)

    too_much = dict(seed_impurity_concentration=0.07 * ureg.dimensionless, separatrix_electron_density=3.3 * ureg.n19)
    *_, root_count, converged = run_forward_extended_lengyel_model_all_roots(**kwargs, **too_much)
    assert int(root_count) == 0
    assert not np.any(np.asarray(converged))
    with pytest.raises(SolverFailure) as excinfo:
        run_forward_extended_lengyel_model_all_roots(**dict(kwargs, raise_on_failure=True), **too_much)
    assert excinfo.value.status is SolverStatus.NO_ROOT


def test_anderson_clears_its_history_on_a_non_finite_update():
    """A NaN update returns the plain update and forgets the history, so a bad iterate cannot poison later mixes."""
    history = []
    state = np.array([1.0, 2.0])
    anderson.anderson_step(history, state, state * 0.9)
    assert history
    out = anderson.anderson_step(history, state, np.array([np.nan, 1.0]))
    assert not history
    assert np.isnan(out[0])
    scales = np.ones(2)
    anderson.anderson_step_linear(history, state, state * 0.9, scales)
    anderson.anderson_step_linear(history, state, np.array([np.inf, 1.0]), scales)
    assert not history


def test_anderson_solves_a_linear_fixed_point_in_a_few_steps():
    """On a contraction x -> A x + b, mixing the recent steps reaches the fixed point far faster than the plain iteration."""
    A = np.array([[0.9, 0.05], [0.0, 0.8]])
    b = np.array([0.3, 0.2])
    exact = np.linalg.solve(np.eye(2) - A, b)
    x, history = np.array([5.0, 5.0]), []
    for _ in range(8):
        x = anderson.anderson_step_linear(history, x, A @ x + b, np.ones(2))
    assert np.max(np.abs(x - exact)) < 1e-6
