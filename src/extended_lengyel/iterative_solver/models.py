"""Public entry points for the four extended Lengyel model variants.

Each wrapper declares the model's units and signature, and delegates to the
unified solver in :mod:`.solver`. The models are registered in the cfspopcon
Algorithm registry under their function names.

Beyond the published NF 2025 formulation, these models include pressure broadening,
divertor enrichment, region-specific heat conductivity, the Moulton flux-expansion
term, per-leg uniform heat entry and the first-lambda_q power fraction. All are inert at
their defaults except the region-specific conductivity, which shifts results by a few percent.

A non-converged solve returns NaN for every physics output and says why in ``solver_status``
(a :class:`.status.SolverStatus` value); check ``converged`` before using the results. Every model
returns ``separatrix_electron_temp`` immediately before ``solver_status``. The single-root models
then end with ``solver_status``, ``solver_iterations`` and ``converged``. ``raise_on_failure=True``
raises :class:`.status.SolverFailure` instead of returning NaN.
"""

import numpy as np
from cfspopcon import declare_algorithm
from cfspopcon.unit_handling import Unitfull, wraps_ufunc

from extended_lengyel.atomic_data.interpolators import RadiationIntegralInterpolator, MeanChargeInterpolator

from .constants import n20_to_m3
from .forward_roots import MAX_ROOT_BRANCHES, solve_forward_all_roots
from .solver import ModelInputs, run_extended_lengyel_solver
from .status import SolverFailure, SolverStatus
from .units import (
    COMMON_TAIL_DEFAULTS,
    FORWARD_ALL_ROOTS_RETURN_KEYS,
    FORWARD_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS,
    FORWARD_RETURN_KEYS,
    INVERSE_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS,
    INVERSE_RETURN_KEYS,
    build_input_units,
    return_units_for,
)


@declare_algorithm(return_keys=list(FORWARD_RETURN_KEYS))
@wraps_ufunc(
    input_units=build_input_units(
        "seed_impurity_concentration",
        "separatrix_electron_density",
        {"use_anderson_acceleration": None, "root_branch": None},
    ),
    return_units=return_units_for(FORWARD_RETURN_KEYS),
    output_core_dims=tuple(() for _ in FORWARD_RETURN_KEYS),
)
def run_forward_extended_lengyel_model(
    seed_impurity_concentration: Unitfull,
    power_crossing_separatrix: Unitfull,
    separatrix_electron_density: Unitfull,
    heat_flux_broadening_factor: Unitfull,
    seed_impurity_radiation_integral: RadiationIntegralInterpolator,
    seed_impurity_mean_charge: MeanChargeInterpolator,
    magnetic_field_on_axis: Unitfull,
    plasma_current: Unitfull,
    parallel_connection_length: Unitfull,
    divertor_parallel_length: Unitfull,
    major_radius: Unitfull,
    minor_radius: Unitfull,
    elongation_psi95: Unitfull,
    triangularity_psi95: Unitfull,
    target_angle_of_incidence: Unitfull,
    fraction_of_P_SOL_to_divertor: Unitfull,
    fixed_impurity_radiation_integral: RadiationIntegralInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_radiation_integral"],
    fixed_impurity_mean_charge: MeanChargeInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_mean_charge"],
    average_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["average_ion_mass"],
    sheath_heat_transmission_factor: Unitfull = COMMON_TAIL_DEFAULTS["sheath_heat_transmission_factor"],
    ratio_of_upstream_to_average_poloidal_field: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_upstream_to_average_poloidal_field"],
    wall_temperature: Unitfull = COMMON_TAIL_DEFAULTS["wall_temperature"],
    SOL_conduction_fraction: Unitfull = COMMON_TAIL_DEFAULTS["SOL_conduction_fraction"],
    ratio_of_molecular_to_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_molecular_to_ion_mass"],
    pressure_broadening_factor: Unitfull = COMMON_TAIL_DEFAULTS["pressure_broadening_factor"],
    divertor_enrichment_factor: Unitfull = COMMON_TAIL_DEFAULTS["divertor_enrichment_factor"],
    separatrix_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_mach_number"],
    separatrix_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_ion_to_electron_temp"],
    separatrix_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_electron_to_ion_density"],
    target_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_ion_to_electron_temp"],
    target_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_electron_to_ion_density"],
    target_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["target_mach_number"],
    target_ion_adiabatic_index: Unitfull = COMMON_TAIL_DEFAULTS["target_ion_adiabatic_index"],
    toroidal_flux_expansion: Unitfull = COMMON_TAIL_DEFAULTS["toroidal_flux_expansion"],
    flux_expansion_upstream_to_xpoint: Unitfull = COMMON_TAIL_DEFAULTS["flux_expansion_upstream_to_xpoint"],
    assume_point_heat_source_for_divertor: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_divertor"],
    assume_point_heat_source_for_main_chamber: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_main_chamber"],
    fraction_of_power_in_first_lambda_q: Unitfull = COMMON_TAIL_DEFAULTS["fraction_of_power_in_first_lambda_q"],
    maximum_iterations: int = COMMON_TAIL_DEFAULTS["maximum_iterations"],
    raise_on_failure: bool = COMMON_TAIL_DEFAULTS["raise_on_failure"],
    use_anderson_acceleration: bool = True,
    root_branch: str = "coldest",
):
    """Calculate the target electron temperature resulting from a fixed impurity seeding.

    ``root_branch="coldest"`` returns the coldest steady state the loop can sit on (a power-balance scan seeds the loop; about
    7x slower per solve); ``"hot"`` returns the root of the Anderson-first loop.
    ``use_anderson_acceleration=False`` runs the plain fixed-point loop alone, with no root scan, so ``root_branch`` has no effect
    (it is only validated); it can return a hotter root than the default where several exist, and it can hit the iteration cap
    where the default converges.
    """
    p = ModelInputs.from_wrapper_args(**locals())
    r = run_extended_lengyel_solver(p, mode="forward", fixed_neutral_pressure=False)
    return (
        r.target_electron_temp,
        r.target_electron_flux,
        r.target_neutral_pressure,
        r.alpha_t,
        r.q_parallel,
        r.heat_flux_perp_to_target,
        r.separatrix_z_effective,
        r.separatrix_electron_temp,
        int(r.status),
        r.iterations,
        r.converged,
    )


@declare_algorithm(return_keys=list(FORWARD_ALL_ROOTS_RETURN_KEYS))
@wraps_ufunc(
    input_units=build_input_units("seed_impurity_concentration", "separatrix_electron_density"),
    return_units=return_units_for(FORWARD_ALL_ROOTS_RETURN_KEYS),
    output_core_dims=tuple(() if key == "root_count" else ("root_branch",) for key in FORWARD_ALL_ROOTS_RETURN_KEYS),
)
def run_forward_extended_lengyel_model_all_roots(
    seed_impurity_concentration: Unitfull,
    power_crossing_separatrix: Unitfull,
    separatrix_electron_density: Unitfull,
    heat_flux_broadening_factor: Unitfull,
    seed_impurity_radiation_integral: RadiationIntegralInterpolator,
    seed_impurity_mean_charge: MeanChargeInterpolator,
    magnetic_field_on_axis: Unitfull,
    plasma_current: Unitfull,
    parallel_connection_length: Unitfull,
    divertor_parallel_length: Unitfull,
    major_radius: Unitfull,
    minor_radius: Unitfull,
    elongation_psi95: Unitfull,
    triangularity_psi95: Unitfull,
    target_angle_of_incidence: Unitfull,
    fraction_of_P_SOL_to_divertor: Unitfull,
    fixed_impurity_radiation_integral: RadiationIntegralInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_radiation_integral"],
    fixed_impurity_mean_charge: MeanChargeInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_mean_charge"],
    average_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["average_ion_mass"],
    sheath_heat_transmission_factor: Unitfull = COMMON_TAIL_DEFAULTS["sheath_heat_transmission_factor"],
    ratio_of_upstream_to_average_poloidal_field: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_upstream_to_average_poloidal_field"],
    wall_temperature: Unitfull = COMMON_TAIL_DEFAULTS["wall_temperature"],
    SOL_conduction_fraction: Unitfull = COMMON_TAIL_DEFAULTS["SOL_conduction_fraction"],
    ratio_of_molecular_to_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_molecular_to_ion_mass"],
    pressure_broadening_factor: Unitfull = COMMON_TAIL_DEFAULTS["pressure_broadening_factor"],
    divertor_enrichment_factor: Unitfull = COMMON_TAIL_DEFAULTS["divertor_enrichment_factor"],
    separatrix_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_mach_number"],
    separatrix_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_ion_to_electron_temp"],
    separatrix_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_electron_to_ion_density"],
    target_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_ion_to_electron_temp"],
    target_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_electron_to_ion_density"],
    target_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["target_mach_number"],
    target_ion_adiabatic_index: Unitfull = COMMON_TAIL_DEFAULTS["target_ion_adiabatic_index"],
    toroidal_flux_expansion: Unitfull = COMMON_TAIL_DEFAULTS["toroidal_flux_expansion"],
    flux_expansion_upstream_to_xpoint: Unitfull = COMMON_TAIL_DEFAULTS["flux_expansion_upstream_to_xpoint"],
    assume_point_heat_source_for_divertor: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_divertor"],
    assume_point_heat_source_for_main_chamber: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_main_chamber"],
    fraction_of_power_in_first_lambda_q: Unitfull = COMMON_TAIL_DEFAULTS["fraction_of_power_in_first_lambda_q"],
    maximum_iterations: int = COMMON_TAIL_DEFAULTS["maximum_iterations"],
    raise_on_failure: bool = COMMON_TAIL_DEFAULTS["raise_on_failure"],
):
    """Calculate every target electron temperature the fixed impurity seeding admits, coldest first.

    This scans the power balance for every steady state (``run_forward_extended_lengyel_model`` returns one of them,
    chosen by ``root_branch``). Outputs carry a ``root_branch`` dimension of length ``MAX_ROOT_BRANCHES`` in ascending
    target temperature, NaN-padded, with ``converged`` False and ``solver_status`` NO_ROOT in unused slots; ``root_count``
    is the number found, which can exceed ``MAX_ROOT_BRANCHES`` (only the coldest ones are returned then).
    No root at all (the seeding is too weak or too strong for any detached state) is ``root_count`` 0;
    ``raise_on_failure=True`` raises :class:`.status.SolverFailure` (NO_ROOT) for that, or the status of any root that did not converge.
    """
    p = ModelInputs.from_wrapper_args(**locals())
    results, root_count = solve_forward_all_roots(p)
    n = len(results)
    if raise_on_failure:
        if n == 0:
            raise SolverFailure(SolverStatus.NO_ROOT)
        for r in results:
            if not r.converged:
                raise SolverFailure(r.status)

    def branches(values, fill=np.nan):
        return np.array([*values, *[fill] * (MAX_ROOT_BRANCHES - n)])

    return (
        branches(r.target_electron_temp for r in results),
        branches(r.target_electron_flux for r in results),
        branches(r.target_neutral_pressure for r in results),
        branches(r.alpha_t for r in results),
        branches(r.q_parallel for r in results),
        branches(r.heat_flux_perp_to_target for r in results),
        branches(r.separatrix_z_effective for r in results),
        branches(r.separatrix_electron_temp for r in results),
        branches((int(r.status) for r in results), fill=int(SolverStatus.NO_ROOT)),
        branches((r.iterations for r in results), fill=0),
        root_count,
        branches((r.converged for r in results), fill=False),
    )


@declare_algorithm(return_keys=list(FORWARD_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS))
@wraps_ufunc(
    input_units=build_input_units("seed_impurity_concentration", "target_neutral_pressure"),
    return_units=return_units_for(FORWARD_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS),
    output_core_dims=tuple(() for _ in FORWARD_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS),
)
def run_forward_extended_lengyel_model_with_fixed_neutral_pressure(
    seed_impurity_concentration: Unitfull,
    power_crossing_separatrix: Unitfull,
    target_neutral_pressure: Unitfull,
    heat_flux_broadening_factor: Unitfull,
    seed_impurity_radiation_integral: RadiationIntegralInterpolator,
    seed_impurity_mean_charge: MeanChargeInterpolator,
    magnetic_field_on_axis: Unitfull,
    plasma_current: Unitfull,
    parallel_connection_length: Unitfull,
    divertor_parallel_length: Unitfull,
    major_radius: Unitfull,
    minor_radius: Unitfull,
    elongation_psi95: Unitfull,
    triangularity_psi95: Unitfull,
    target_angle_of_incidence: Unitfull,
    fraction_of_P_SOL_to_divertor: Unitfull,
    fixed_impurity_radiation_integral: RadiationIntegralInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_radiation_integral"],
    fixed_impurity_mean_charge: MeanChargeInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_mean_charge"],
    average_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["average_ion_mass"],
    sheath_heat_transmission_factor: Unitfull = COMMON_TAIL_DEFAULTS["sheath_heat_transmission_factor"],
    ratio_of_upstream_to_average_poloidal_field: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_upstream_to_average_poloidal_field"],
    wall_temperature: Unitfull = COMMON_TAIL_DEFAULTS["wall_temperature"],
    SOL_conduction_fraction: Unitfull = COMMON_TAIL_DEFAULTS["SOL_conduction_fraction"],
    ratio_of_molecular_to_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_molecular_to_ion_mass"],
    pressure_broadening_factor: Unitfull = COMMON_TAIL_DEFAULTS["pressure_broadening_factor"],
    divertor_enrichment_factor: Unitfull = COMMON_TAIL_DEFAULTS["divertor_enrichment_factor"],
    separatrix_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_mach_number"],
    separatrix_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_ion_to_electron_temp"],
    separatrix_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_electron_to_ion_density"],
    target_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_ion_to_electron_temp"],
    target_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_electron_to_ion_density"],
    target_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["target_mach_number"],
    target_ion_adiabatic_index: Unitfull = COMMON_TAIL_DEFAULTS["target_ion_adiabatic_index"],
    toroidal_flux_expansion: Unitfull = COMMON_TAIL_DEFAULTS["toroidal_flux_expansion"],
    flux_expansion_upstream_to_xpoint: Unitfull = COMMON_TAIL_DEFAULTS["flux_expansion_upstream_to_xpoint"],
    assume_point_heat_source_for_divertor: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_divertor"],
    assume_point_heat_source_for_main_chamber: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_main_chamber"],
    fraction_of_power_in_first_lambda_q: Unitfull = COMMON_TAIL_DEFAULTS["fraction_of_power_in_first_lambda_q"],
    maximum_iterations: int = COMMON_TAIL_DEFAULTS["maximum_iterations"],
    raise_on_failure: bool = COMMON_TAIL_DEFAULTS["raise_on_failure"],
):
    """Calculate the target electron temperature from a fixed impurity seeding and divertor neutral pressure."""
    p = ModelInputs.from_wrapper_args(**locals())
    r = run_extended_lengyel_solver(p, mode="forward", fixed_neutral_pressure=True)
    return (
        r.target_electron_temp,
        r.separatrix_electron_density * n20_to_m3,  # n20 -> m^-3
        r.target_electron_flux,
        r.alpha_t,
        r.q_parallel,
        r.heat_flux_perp_to_target,
        r.separatrix_z_effective,
        r.separatrix_electron_temp,
        int(r.status),
        r.iterations,
        r.converged,
    )


@declare_algorithm(return_keys=list(INVERSE_RETURN_KEYS))
@wraps_ufunc(
    input_units=build_input_units("target_electron_temp", "separatrix_electron_density"),
    return_units=return_units_for(INVERSE_RETURN_KEYS),
    output_core_dims=tuple(() for _ in INVERSE_RETURN_KEYS),
)
def run_inverse_extended_lengyel_model(
    target_electron_temp: Unitfull,
    power_crossing_separatrix: Unitfull,
    separatrix_electron_density: Unitfull,
    heat_flux_broadening_factor: Unitfull,
    seed_impurity_radiation_integral: RadiationIntegralInterpolator,
    seed_impurity_mean_charge: MeanChargeInterpolator,
    magnetic_field_on_axis: Unitfull,
    plasma_current: Unitfull,
    parallel_connection_length: Unitfull,
    divertor_parallel_length: Unitfull,
    major_radius: Unitfull,
    minor_radius: Unitfull,
    elongation_psi95: Unitfull,
    triangularity_psi95: Unitfull,
    target_angle_of_incidence: Unitfull,
    fraction_of_P_SOL_to_divertor: Unitfull,
    fixed_impurity_radiation_integral: RadiationIntegralInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_radiation_integral"],
    fixed_impurity_mean_charge: MeanChargeInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_mean_charge"],
    average_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["average_ion_mass"],
    sheath_heat_transmission_factor: Unitfull = COMMON_TAIL_DEFAULTS["sheath_heat_transmission_factor"],
    ratio_of_upstream_to_average_poloidal_field: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_upstream_to_average_poloidal_field"],
    wall_temperature: Unitfull = COMMON_TAIL_DEFAULTS["wall_temperature"],
    SOL_conduction_fraction: Unitfull = COMMON_TAIL_DEFAULTS["SOL_conduction_fraction"],
    ratio_of_molecular_to_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_molecular_to_ion_mass"],
    pressure_broadening_factor: Unitfull = COMMON_TAIL_DEFAULTS["pressure_broadening_factor"],
    divertor_enrichment_factor: Unitfull = COMMON_TAIL_DEFAULTS["divertor_enrichment_factor"],
    separatrix_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_mach_number"],
    separatrix_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_ion_to_electron_temp"],
    separatrix_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_electron_to_ion_density"],
    target_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_ion_to_electron_temp"],
    target_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_electron_to_ion_density"],
    target_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["target_mach_number"],
    target_ion_adiabatic_index: Unitfull = COMMON_TAIL_DEFAULTS["target_ion_adiabatic_index"],
    toroidal_flux_expansion: Unitfull = COMMON_TAIL_DEFAULTS["toroidal_flux_expansion"],
    flux_expansion_upstream_to_xpoint: Unitfull = COMMON_TAIL_DEFAULTS["flux_expansion_upstream_to_xpoint"],
    assume_point_heat_source_for_divertor: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_divertor"],
    assume_point_heat_source_for_main_chamber: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_main_chamber"],
    fraction_of_power_in_first_lambda_q: Unitfull = COMMON_TAIL_DEFAULTS["fraction_of_power_in_first_lambda_q"],
    maximum_iterations: int = COMMON_TAIL_DEFAULTS["maximum_iterations"],
    raise_on_failure: bool = COMMON_TAIL_DEFAULTS["raise_on_failure"],
):
    """Calculate the impurity concentration required to reach a given target electron temperature."""
    p = ModelInputs.from_wrapper_args(**locals())
    r = run_extended_lengyel_solver(p, mode="inverse", fixed_neutral_pressure=False)
    return (
        r.seed_impurity_concentration,
        r.target_electron_flux,
        r.target_neutral_pressure,
        r.alpha_t,
        r.q_parallel,
        r.heat_flux_perp_to_target,
        r.separatrix_z_effective,
        r.separatrix_electron_temp,
        int(r.status),
        r.iterations,
        r.converged,
    )


@declare_algorithm(return_keys=list(INVERSE_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS))
@wraps_ufunc(
    input_units=build_input_units("target_electron_temp", "target_neutral_pressure"),
    return_units=return_units_for(INVERSE_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS),
    output_core_dims=tuple(() for _ in INVERSE_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS),
)
def run_inverse_extended_lengyel_model_with_fixed_neutral_pressure(
    target_electron_temp: Unitfull,
    power_crossing_separatrix: Unitfull,
    target_neutral_pressure: Unitfull,
    heat_flux_broadening_factor: Unitfull,
    seed_impurity_radiation_integral: RadiationIntegralInterpolator,
    seed_impurity_mean_charge: MeanChargeInterpolator,
    magnetic_field_on_axis: Unitfull,
    plasma_current: Unitfull,
    parallel_connection_length: Unitfull,
    divertor_parallel_length: Unitfull,
    major_radius: Unitfull,
    minor_radius: Unitfull,
    elongation_psi95: Unitfull,
    triangularity_psi95: Unitfull,
    target_angle_of_incidence: Unitfull,
    fraction_of_P_SOL_to_divertor: Unitfull,
    fixed_impurity_radiation_integral: RadiationIntegralInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_radiation_integral"],
    fixed_impurity_mean_charge: MeanChargeInterpolator | None = COMMON_TAIL_DEFAULTS["fixed_impurity_mean_charge"],
    average_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["average_ion_mass"],
    sheath_heat_transmission_factor: Unitfull = COMMON_TAIL_DEFAULTS["sheath_heat_transmission_factor"],
    ratio_of_upstream_to_average_poloidal_field: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_upstream_to_average_poloidal_field"],
    wall_temperature: Unitfull = COMMON_TAIL_DEFAULTS["wall_temperature"],
    SOL_conduction_fraction: Unitfull = COMMON_TAIL_DEFAULTS["SOL_conduction_fraction"],
    ratio_of_molecular_to_ion_mass: Unitfull = COMMON_TAIL_DEFAULTS["ratio_of_molecular_to_ion_mass"],
    pressure_broadening_factor: Unitfull = COMMON_TAIL_DEFAULTS["pressure_broadening_factor"],
    divertor_enrichment_factor: Unitfull = COMMON_TAIL_DEFAULTS["divertor_enrichment_factor"],
    separatrix_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_mach_number"],
    separatrix_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_ion_to_electron_temp"],
    separatrix_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["separatrix_ratio_of_electron_to_ion_density"],
    target_ratio_of_ion_to_electron_temp: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_ion_to_electron_temp"],
    target_ratio_of_electron_to_ion_density: Unitfull = COMMON_TAIL_DEFAULTS["target_ratio_of_electron_to_ion_density"],
    target_mach_number: Unitfull = COMMON_TAIL_DEFAULTS["target_mach_number"],
    target_ion_adiabatic_index: Unitfull = COMMON_TAIL_DEFAULTS["target_ion_adiabatic_index"],
    toroidal_flux_expansion: Unitfull = COMMON_TAIL_DEFAULTS["toroidal_flux_expansion"],
    flux_expansion_upstream_to_xpoint: Unitfull = COMMON_TAIL_DEFAULTS["flux_expansion_upstream_to_xpoint"],
    assume_point_heat_source_for_divertor: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_divertor"],
    assume_point_heat_source_for_main_chamber: bool = COMMON_TAIL_DEFAULTS["assume_point_heat_source_for_main_chamber"],
    fraction_of_power_in_first_lambda_q: Unitfull = COMMON_TAIL_DEFAULTS["fraction_of_power_in_first_lambda_q"],
    maximum_iterations: int = COMMON_TAIL_DEFAULTS["maximum_iterations"],
    raise_on_failure: bool = COMMON_TAIL_DEFAULTS["raise_on_failure"],
):
    """Calculate the impurity concentration required to reach a given target electron temperature and divertor neutral pressure."""
    p = ModelInputs.from_wrapper_args(**locals())
    r = run_extended_lengyel_solver(p, mode="inverse", fixed_neutral_pressure=True)
    return (
        r.seed_impurity_concentration,
        r.separatrix_electron_density * n20_to_m3,  # n20 -> m^-3
        r.target_electron_flux,
        r.alpha_t,
        r.q_parallel,
        r.heat_flux_perp_to_target,
        r.separatrix_z_effective,
        r.separatrix_electron_temp,
        int(r.status),
        r.iterations,
        r.converged,
    )
