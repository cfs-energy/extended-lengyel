"""Shared unit declarations for the wraps_ufunc decorators of the four public model wrappers."""

from typing import Any

from cfspopcon.unit_handling import ureg

from .constants import FRACTION_OF_POWER_IN_FIRST_LAMBDA_Q

# Units for the mode-specific leading arguments
DRIVING_UNITS = {
    "seed_impurity_concentration": ureg.dimensionless,
    "target_electron_temp": ureg.eV,
}
CONSTRAINT_UNITS = {
    "separatrix_electron_density": ureg.m**-3,
    "target_neutral_pressure": ureg.Pa,
}

# Units for the arguments shared by all four models, in signature order
COMMON_TAIL_INPUT_UNITS = dict(
    heat_flux_broadening_factor=ureg.dimensionless,
    seed_impurity_radiation_integral=None,
    seed_impurity_mean_charge=None,
    magnetic_field_on_axis=ureg.T,
    plasma_current=ureg.MA,
    parallel_connection_length=ureg.m,
    divertor_parallel_length=ureg.m,
    major_radius=ureg.m,
    minor_radius=ureg.m,
    elongation_psi95=ureg.dimensionless,
    triangularity_psi95=ureg.dimensionless,
    target_angle_of_incidence=ureg.degree,
    fraction_of_P_SOL_to_divertor=ureg.dimensionless,
    fixed_impurity_radiation_integral=None,
    fixed_impurity_mean_charge=None,
    average_ion_mass=ureg.amu,
    sheath_heat_transmission_factor=ureg.dimensionless,
    ratio_of_upstream_to_average_poloidal_field=ureg.dimensionless,
    wall_temperature=ureg.K,
    SOL_conduction_fraction=ureg.dimensionless,
    ratio_of_molecular_to_ion_mass=ureg.dimensionless,
    pressure_broadening_factor=ureg.dimensionless,
    divertor_enrichment_factor=ureg.dimensionless,
    separatrix_mach_number=ureg.dimensionless,
    separatrix_ratio_of_ion_to_electron_temp=ureg.dimensionless,
    separatrix_ratio_of_electron_to_ion_density=ureg.dimensionless,
    target_ratio_of_ion_to_electron_temp=ureg.dimensionless,
    target_ratio_of_electron_to_ion_density=ureg.dimensionless,
    target_mach_number=ureg.dimensionless,
    target_ion_adiabatic_index=ureg.dimensionless,
    toroidal_flux_expansion=ureg.dimensionless,
    flux_expansion_upstream_to_xpoint=ureg.dimensionless,
    assume_point_heat_source_for_divertor=None,
    assume_point_heat_source_for_main_chamber=None,
    fraction_of_power_in_first_lambda_q=ureg.dimensionless,
    maximum_iterations=None,
    raise_on_failure=None,
)

# Defaults shared by all five model wrappers and by ``model_inputs_from_dataset``, in signature order.
COMMON_TAIL_DEFAULTS: dict[str, Any] = dict(
    fixed_impurity_radiation_integral=None,
    fixed_impurity_mean_charge=None,
    average_ion_mass=2.0 * ureg.amu,
    sheath_heat_transmission_factor=7.5 * ureg.dimensionless,
    ratio_of_upstream_to_average_poloidal_field=4.0 / 3.0 * ureg.dimensionless,
    wall_temperature=300.0 * ureg.K,
    SOL_conduction_fraction=1.0 * ureg.dimensionless,
    ratio_of_molecular_to_ion_mass=2.0 * ureg.dimensionless,
    pressure_broadening_factor=1.0 * ureg.dimensionless,
    divertor_enrichment_factor=1.0 * ureg.dimensionless,
    separatrix_mach_number=0.0 * ureg.dimensionless,
    separatrix_ratio_of_ion_to_electron_temp=1.0 * ureg.dimensionless,
    separatrix_ratio_of_electron_to_ion_density=1.0 * ureg.dimensionless,
    target_ratio_of_ion_to_electron_temp=1.0 * ureg.dimensionless,
    target_ratio_of_electron_to_ion_density=1.0 * ureg.dimensionless,
    target_mach_number=1.0 * ureg.dimensionless,
    target_ion_adiabatic_index=1.0 * ureg.dimensionless,
    toroidal_flux_expansion=1.0 * ureg.dimensionless,
    flux_expansion_upstream_to_xpoint=1.0 * ureg.dimensionless,
    assume_point_heat_source_for_divertor=True,
    assume_point_heat_source_for_main_chamber=True,
    fraction_of_power_in_first_lambda_q=FRACTION_OF_POWER_IN_FIRST_LAMBDA_Q * ureg.dimensionless,
    maximum_iterations=1000,
    raise_on_failure=False,
)


def build_input_units(driving_key: str, constraint_key: str, extra_inputs: dict | None = None) -> dict:
    """Build the full wraps_ufunc input_units dict for one model variant.

    Args:
        driving_key: "seed_impurity_concentration" (forward) or "target_electron_temp" (inverse).
        constraint_key: "separatrix_electron_density" (fixed density) or "target_neutral_pressure" (fixed neutral pressure).
        extra_inputs: units of arguments only this variant takes, appended after the common tail.
    """
    return {
        driving_key: DRIVING_UNITS[driving_key],
        "power_crossing_separatrix": ureg.MW,
        constraint_key: CONSTRAINT_UNITS[constraint_key],
        **COMMON_TAIL_INPUT_UNITS,
        **(extra_inputs or {}),
    }


# Canonical units for every possible return key; each model selects its keys below.
RETURN_UNITS = {
    "seed_impurity_concentration": ureg.dimensionless,
    "target_electron_temp": ureg.eV,
    "separatrix_electron_density": ureg.m**-3,
    "target_electron_flux": ureg.m**-2 * ureg.s**-1,
    "target_neutral_pressure": ureg.Pa,
    "alpha_t": ureg.dimensionless,
    "q_parallel": ureg.W / ureg.m**2,
    "heat_flux_perp_to_target": ureg.W / ureg.m**2,
    "separatrix_z_effective": ureg.dimensionless,
    "separatrix_electron_temp": ureg.eV,
    "converged": None,
    "solver_status": None,
    "solver_iterations": None,
    "root_count": None,
}

FORWARD_RETURN_KEYS = (
    "target_electron_temp",
    "target_electron_flux",
    "target_neutral_pressure",
    "alpha_t",
    "q_parallel",
    "heat_flux_perp_to_target",
    "separatrix_z_effective",
    "separatrix_electron_temp",
    "solver_status",
    "solver_iterations",
    "converged",
)
FORWARD_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS = (
    "target_electron_temp",
    "separatrix_electron_density",
    "target_electron_flux",
    "alpha_t",
    "q_parallel",
    "heat_flux_perp_to_target",
    "separatrix_z_effective",
    "separatrix_electron_temp",
    "solver_status",
    "solver_iterations",
    "converged",
)
# Same outputs as the forward model, each with a ``root_branch`` dimension (coldest root first, NaN-padded), plus the root count.
FORWARD_ALL_ROOTS_RETURN_KEYS = (*FORWARD_RETURN_KEYS[:-1], "root_count", "converged")
INVERSE_RETURN_KEYS = (
    "seed_impurity_concentration",
    "target_electron_flux",
    "target_neutral_pressure",
    "alpha_t",
    "q_parallel",
    "heat_flux_perp_to_target",
    "separatrix_z_effective",
    "separatrix_electron_temp",
    "solver_status",
    "solver_iterations",
    "converged",
)
INVERSE_FIXED_NEUTRAL_PRESSURE_RETURN_KEYS = (
    "seed_impurity_concentration",
    "separatrix_electron_density",
    "target_electron_flux",
    "alpha_t",
    "q_parallel",
    "heat_flux_perp_to_target",
    "separatrix_z_effective",
    "separatrix_electron_temp",
    "solver_status",
    "solver_iterations",
    "converged",
)


def return_units_for(keys: tuple[str, ...]) -> dict:
    """Select the wraps_ufunc return_units dict for the given return keys."""
    return {key: RETURN_UNITS[key] for key in keys}
