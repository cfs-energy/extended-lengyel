"""Common initialization routines (shared by several models)."""

import numpy as np
from cfspopcon import declare_algorithm
from cfspopcon.named_options import AtomicSpecies
from cfspopcon.unit_handling import convert_units, ureg, wraps_ufunc

from .atomic_data.adas import AtomicSpeciesAdasData
from .directories import radas_dir
from .iterative_solver.physics import (
    calc_ion_sound_speed,
    calc_poloidal_field_and_safety_factor,
    calc_sheath_electron_density,
    calc_sheath_electron_flux,
    calc_upstream_toroidal_field,
)

from cfspopcon.helpers import get_item as item


@declare_algorithm(return_keys=["radas_dir"])
def set_radas_dir():
    """Sets the radas directory."""
    return radas_dir


@declare_algorithm(return_keys=["deuterium_adas_data"])
def read_deuterium_adas_data(reference_ne_tau, radas_dir=None):
    """Read in the deuterium radas data."""
    radas_dir = item(radas_dir)
    return AtomicSpeciesAdasData(species_name="deuterium", reference_ne_tau=reference_ne_tau, radas_dir=radas_dir)


@declare_algorithm(return_keys=["impurity_adas_data"])
def read_impurity_adas_data(impurity_species: AtomicSpecies, reference_ne_tau, radas_dir=None):
    """Read in the radas data corresponding to the specified edge impurity species."""
    impurity_species = item(impurity_species)
    radas_dir = item(radas_dir)

    return AtomicSpeciesAdasData(species_name=impurity_species, reference_ne_tau=reference_ne_tau, radas_dir=radas_dir)


@declare_algorithm(return_keys=["parallel_to_perp_factor"])
def calc_parallel_to_perp_factor(target_angle_of_incidence):
    """Calculate the projection of parallel quantities into perpendicular-to-target quantities.

    i.e. q_perp = parallel_to_perp_factor * q_parallel
    """
    return np.sin(convert_units(target_angle_of_incidence, ureg.radian))


@declare_algorithm(return_keys=["lambda_q"])
def calc_lambda_q_from_lambda_int(lambda_int, heat_flux_broadening_factor):
    """Calculate lambda-q from lambda-int, assuming a fixed ratio between the two."""
    return lambda_int / heat_flux_broadening_factor


@declare_algorithm(return_keys=["target_q_parallel"])
def calc_target_q_parallel(heat_flux_perp_to_target, parallel_to_perp_factor):
    """Calculate the parallel heat flux density at the target."""
    return heat_flux_perp_to_target / parallel_to_perp_factor


@declare_algorithm(return_keys=["flux_tube_cross_section_area_in_divertor"])
def calc_flux_tube_cross_section_area_in_divertor(major_radius, minor_radius, lambda_int, B_t_out_mid, B_pol_out_mid):
    """Calculate the cross-sectional flux_tube_cross_section_area of the flux tube in the divertor."""
    major_radius_at_OMP = major_radius + minor_radius
    circumference_at_OMP = 2.0 * np.pi * major_radius_at_OMP

    return circumference_at_OMP * lambda_int * np.sin(np.arctan(B_pol_out_mid / B_t_out_mid))


@declare_algorithm(return_keys=["flux_tube_cross_section_area_out_of_divertor"])
def calc_flux_tube_cross_section_area_out_of_divertor(major_radius, minor_radius, lambda_q, B_t_out_mid, B_pol_out_mid):
    """Calculate the cross-sectional flux_tube_cross_section_area of the flux tube above the X-point."""
    major_radius_at_OMP = major_radius + minor_radius
    circumference_at_OMP = 2.0 * np.pi * major_radius_at_OMP

    return circumference_at_OMP * lambda_q * np.sin(np.arctan(B_pol_out_mid / B_t_out_mid))


@declare_algorithm(return_keys=["sound_speed_at_target"])
@wraps_ufunc(
    input_units=dict(
        target_electron_temp=ureg.eV,
        average_ion_mass=ureg.amu,
        target_ratio_of_ion_to_electron_temp=ureg.dimensionless,
        target_ratio_of_electron_to_ion_density=ureg.dimensionless,
        target_ion_adiabatic_index=ureg.dimensionless,
    ),
    return_units=dict(sound_speed_at_target=ureg.m / ureg.s),
    vectorize=False,
)
def calc_sound_speed_at_target(
    target_electron_temp,
    average_ion_mass,
    target_ratio_of_ion_to_electron_temp=1.0 * ureg.dimensionless,
    target_ratio_of_electron_to_ion_density=1.0 * ureg.dimensionless,
    target_ion_adiabatic_index=1.0 * ureg.dimensionless,
):
    """Calculate the target sound speed from tau = T_i/T_e, z = n_e/n_i and the ion adiabatic index (1 is Stangeby 2018 eqs 21-23)."""
    return calc_ion_sound_speed(
        target_electron_temp,
        target_ratio_of_ion_to_electron_temp,
        target_ratio_of_electron_to_ion_density,
        average_ion_mass,
        target_ion_adiabatic_index,
    )


@declare_algorithm(return_keys=["franck_condon_neutral_velocity"])
def calc_franck_condon_neutral_velocity(average_ion_mass, franck_condon_energy=5.0 * ureg.eV):
    """Calculate the mean thermal velocity of Franck-Condon neutrals."""
    return 0.25 * np.sqrt(8.0 / np.pi * franck_condon_energy / average_ion_mass)


@declare_algorithm(return_keys=["target_electron_density"])
@wraps_ufunc(
    input_units=dict(
        target_q_parallel=ureg.W / ureg.m**2,
        target_electron_temp=ureg.eV,
        sound_speed_at_target=ureg.m / ureg.s,
        sheath_heat_transmission_factor=ureg.dimensionless,
        target_mach_number=ureg.dimensionless,
    ),
    return_units=dict(target_electron_density=ureg.m**-3),
    vectorize=False,
)
def calc_target_electron_density(
    target_q_parallel,
    target_electron_temp,
    sound_speed_at_target,
    sheath_heat_transmission_factor,
    target_mach_number=1.0 * ureg.dimensionless,
):
    """Calculate the density at the divertor target from q = gamma T_e e n M c_s."""
    return calc_sheath_electron_density(
        target_q_parallel, target_electron_temp, sound_speed_at_target, sheath_heat_transmission_factor, target_mach_number
    )


@declare_algorithm(return_keys=["target_electron_flux", "target_electron_flux_perp_to_target"])
def calc_target_electron_flux(
    target_electron_density, sound_speed_at_target, parallel_to_perp_factor, target_mach_number=1.0 * ureg.dimensionless
):
    """Calculate the parallel and perpendicular particle fluxes to the target (n_e,t M c_s,t)."""
    target_electron_flux = calc_sheath_electron_flux(target_electron_density, sound_speed_at_target, target_mach_number)
    target_electron_flux_perp_to_target = target_electron_flux * parallel_to_perp_factor
    return target_electron_flux, target_electron_flux_perp_to_target


@declare_algorithm(return_keys=["target_neutral_pressure"])
def calc_target_neutral_pressure(target_electron_flux, parallel_to_perp_factor, neutral_flux_density_factor):
    """Calculate the divertor neutral pressure, with neutral_flux_density_factor from cfspopcon's calc_neutral_flux_density_factor."""
    return target_electron_flux * parallel_to_perp_factor / neutral_flux_density_factor


@declare_algorithm(return_keys=["fast_neutral_velocity"])
def calc_fast_neutral_velocity(franck_condon_neutral_velocity, fast_neutral_penetration_factor):
    """Calculate the velocity of fast neutrals.

    These neutrals represent those which travel outside of the flux tube, and therefore
    penetrate further separatrix.
    """
    return franck_condon_neutral_velocity * fast_neutral_penetration_factor


@declare_algorithm(return_keys=["franck_condon_neutral_flux_at_target", "fast_neutral_flux_at_target"])
def calc_neutral_recycling_fluxes(target_electron_flux, fast_neutral_fraction):
    """Calculate the neutral fluxes coming from the target in the slow and fast populations.

    This is equal to the incident ion flux, assuming perfect recycling.
    """
    franck_condon_neutral_flux_at_target = target_electron_flux * (1 - fast_neutral_fraction)
    fast_neutral_flux_at_target = target_electron_flux * fast_neutral_fraction
    return franck_condon_neutral_flux_at_target, fast_neutral_flux_at_target


@declare_algorithm(return_keys=["z_effective"])
def calc_z_effective_at_reference_temperature(
    impurity_adas_data: AtomicSpeciesAdasData,
    seed_impurity_concentration,
    reference_electron_temp=30.0 * ureg.eV,
    reference_electron_density=1e20 * ureg.m**-3,
):
    """Calculate the effective charge due to the seeding species, from its mean charge at the reference density and temperature."""
    impurity_adas_data = item(impurity_adas_data)

    mean_z = impurity_adas_data.mean_charge.eval(reference_electron_density, reference_electron_temp)

    return 1.0 + mean_z * (mean_z - 1.0) * seed_impurity_concentration


@declare_algorithm(return_keys=["convective_q_parallel_at_target"])
def calc_convective_q_parallel_at_target(target_electron_density, target_electron_temp, average_ion_mass, sound_speed_at_target):
    """Calculate the convected flux at the target."""
    return (
        5.0 * target_electron_temp * target_electron_density + 0.5 * average_ion_mass * target_electron_density * sound_speed_at_target**2
    ) * sound_speed_at_target


@declare_algorithm(return_keys=["conductive_q_parallel_at_target"])
def calc_conductive_q_parallel_at_target(target_q_parallel, convective_q_parallel_at_target):
    """Calculate the conducted flux at the target."""
    return target_q_parallel - convective_q_parallel_at_target


@declare_algorithm(return_keys=["kappa_e0"])
def calc_kappa_e0():
    """Return the electron heat conductivity.

    N.b. This does not include the Zeff dependence.
    """
    return 2390.0 * ureg.W / (ureg.m * ureg.eV**3.5)


@declare_algorithm(return_keys=["neutral_density_at_target"])
def calc_neutral_density_at_target(target_electron_density, sound_speed_at_target, franck_condon_neutral_velocity):
    """Calculate the neutral density at the target."""
    return target_electron_density * sound_speed_at_target / franck_condon_neutral_velocity


@declare_algorithm(return_keys=["B_t_out_mid", "B_pol_out_mid", "separatrix_average_poloidal_field", "cylindrical_safety_factor"])
@wraps_ufunc(
    input_units=dict(
        magnetic_field_on_axis=ureg.T,
        major_radius=ureg.m,
        minor_radius=ureg.m,
        elongation_psi95=ureg.dimensionless,
        triangularity_psi95=ureg.dimensionless,
        plasma_current=ureg.A,
        ratio_of_upstream_to_average_poloidal_field=ureg.dimensionless,
    ),
    return_units=dict(
        B_t_out_mid=ureg.T,
        B_pol_out_mid=ureg.T,
        separatrix_average_poloidal_field=ureg.T,
        cylindrical_safety_factor=ureg.dimensionless,
    ),
    vectorize=False,
)
def calc_magnetic_field_and_safety_factor(
    magnetic_field_on_axis,
    major_radius,
    minor_radius,
    elongation_psi95,
    triangularity_psi95,
    plasma_current,
    ratio_of_upstream_to_average_poloidal_field,
):
    """Calculate upstream magnetic field."""
    upstream_toroidal_field = calc_upstream_toroidal_field(magnetic_field_on_axis, major_radius, minor_radius)
    poloidal_field = calc_poloidal_field_and_safety_factor(
        magnetic_field_on_axis,
        major_radius,
        minor_radius,
        elongation_psi95,
        triangularity_psi95,
        plasma_current,
        ratio_of_upstream_to_average_poloidal_field,
    )
    return (
        upstream_toroidal_field,
        poloidal_field.upstream_poloidal_field,
        poloidal_field.separatrix_average_poloidal_field,
        poloidal_field.cylindrical_safety_factor,
    )
