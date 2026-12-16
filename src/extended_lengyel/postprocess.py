"""Post-process the results of the Kallenbach model, using the results of the main loop."""

import numpy as np
from cfspopcon import declare_algorithm
from cfspopcon.helpers import get_item as item
from cfspopcon.unit_handling import ureg, wraps_ufunc

from .iterative_solver.constants import FRACTION_OF_POWER_IN_FIRST_LAMBDA_Q
from .iterative_solver.physics import calc_ion_sound_speed


@declare_algorithm(return_keys=["separatrix_electron_density"])
def calc_separatrix_electron_density_from_profile(electron_density):
    """Calculate the upstream electron density."""
    return electron_density.isel(dim_s_parallel=-1)


@declare_algorithm(return_keys=["separatrix_electron_temp"])
def calc_separatrix_electron_temp_from_profile(electron_temp):
    """Calculate the upstream electron temperature."""
    return electron_temp.isel(dim_s_parallel=-1)


@declare_algorithm(return_keys=["q_parallel_profile"])
def calc_q_parallel_profile_from_conductive_and_convective(conductive_q_parallel, convective_q_parallel):
    """Calculate the total parallel heat flux."""
    return conductive_q_parallel + convective_q_parallel


@declare_algorithm(return_keys=["q_parallel"])
def calc_q_parallel_from_profile(q_parallel_profile):
    """Calculate the total parallel heat flux at the OMP."""
    return q_parallel_profile.isel(dim_s_parallel=-1)


@declare_algorithm(return_keys=["target_q_parallel"])
def calc_target_q_parallel_from_profile(q_parallel_profile):
    """Calculate the total parallel heat flux at the target."""
    return q_parallel_profile.isel(dim_s_parallel=0)


@declare_algorithm(return_keys=["SOL_momentum_loss_fraction"])
def calc_SOL_momentum_loss_fraction(target_electron_density, target_electron_temp, separatrix_electron_density, separatrix_electron_temp):
    """Calculate the momentum loss factor, defined such that target_dynamic_pressure = (1 - fmom) * upstream_dynamic_pressure."""
    return 1.0 - (2.0 * target_electron_density * target_electron_temp) / (separatrix_electron_density * separatrix_electron_temp)


@declare_algorithm(return_keys=["SOL_power_loss_fraction"])
def calc_SOL_power_loss_fraction(target_q_parallel, q_parallel):
    """Calculate the power loss factor, defined such that target_heat_flux = (1 - fpow) * upstream_heat_flux."""
    return 1.0 - target_q_parallel / q_parallel


@declare_algorithm(return_keys=["power_crossing_separatrix"])
def calc_power_crossing_separatrix_from_heat_flux_in_flux_tube(
    q_parallel,
    flux_tube_cross_section_area_out_of_divertor,
    fraction_of_P_SOL_to_divertor,
    fraction_of_power_in_first_lambda_q=FRACTION_OF_POWER_IN_FIRST_LAMBDA_Q,
):
    """Calculate the power crossing the separatrix from the heat flux in the modelled flux tube.

    ``fraction_of_P_SOL_to_divertor`` is the share of P_sep reaching this divertor; ``fraction_of_power_in_first_lambda_q``
    is the share of that power carried within the first lambda_q.
    """
    power_towards_outer_divertor_in_flux_tube = q_parallel * flux_tube_cross_section_area_out_of_divertor
    fraction_of_power_in_flux_tube = fraction_of_P_SOL_to_divertor * fraction_of_power_in_first_lambda_q

    power_crossing_separatrix = (1.0 / fraction_of_power_in_flux_tube) * power_towards_outer_divertor_in_flux_tube
    return power_crossing_separatrix


@declare_algorithm(return_keys=["ion_temp"])
def calc_ion_temp(electron_temp):
    """We are assuming Te = Ti."""
    return electron_temp


@declare_algorithm(return_keys=["ion_density"])
def calc_ion_density(electron_density):
    """We are assuming ne = ni."""
    return electron_density


@declare_algorithm(return_keys=["static_pressure"])
def calc_static_pressure(electron_density, electron_temp, ion_temp):
    """Calculate the total static pressure."""
    return electron_density * (electron_temp + ion_temp)


@declare_algorithm(return_keys=["dynamic_pressure"])
def calc_dynamic_pressure(average_ion_mass, electron_density, ion_velocity):
    """Calculate the total dynamic pressure."""
    return average_ion_mass * electron_density * ion_velocity**2


@declare_algorithm(return_keys=["total_pressure"])
def calc_total_pressure(static_pressure, dynamic_pressure):
    """Calculate the total static and dynamic pressure."""
    return static_pressure + dynamic_pressure


@declare_algorithm(return_keys=["separatrix_total_pressure"])
def calc_separatrix_total_pressure_from_profile(total_pressure):
    """Calculate the total pressure at the OMP."""
    return total_pressure.isel(dim_s_parallel=-1)


@declare_algorithm(return_keys=["sound_speed"])
@wraps_ufunc(
    input_units=dict(
        electron_temp=ureg.eV, ion_temp=ureg.eV, electron_density=ureg.m**-3, ion_density=ureg.m**-3, average_ion_mass=ureg.amu
    ),
    return_units=dict(sound_speed=ureg.m / ureg.s),
    vectorize=False,
)
def calc_sound_speed(electron_temp, ion_temp, electron_density, ion_density, average_ion_mass):
    """Calculate the local sound speed (Stangeby 2018 eqs 21-23) with tau = T_i/T_e and z = n_e/n_i; isothermal ions, unlike the target."""
    return calc_ion_sound_speed(electron_temp, ion_temp / electron_temp, electron_density / ion_density, average_ion_mass)


@declare_algorithm(return_keys=["mach_number"])
def calc_mach_number(ion_velocity, sound_speed):
    """Calculate the local Mach number."""
    return ion_velocity / sound_speed


@declare_algorithm(return_keys=["charge_exchange_power_loss_density"])
def calc_charge_exchange_power_loss_density(deuterium_adas_data, electron_density, electron_temp, neutral_density, ion_density):
    """Calculate the charge-exchange power loss density."""
    deuterium_adas_data = item(deuterium_adas_data)
    charge_exchange_rate = deuterium_adas_data.charge_exchange_rate.eval(electron_density, electron_temp) * neutral_density * ion_density
    return electron_temp * charge_exchange_rate


@declare_algorithm(return_keys=["ionization_power_loss_density"])
def calc_ionization_power_loss_density(
    hydrogen_effective_ionization_energy, deuterium_adas_data, electron_density, electron_temp, neutral_density
):
    """Calculate the ionization power loss density."""
    deuterium_adas_data = item(deuterium_adas_data)
    ionization_rate = deuterium_adas_data.ionization_rate.eval(electron_density, electron_temp) * electron_density * neutral_density
    return hydrogen_effective_ionization_energy * ionization_rate


@declare_algorithm(return_keys=["hydrogen_radiated_power_density"])
def calc_hydrogen_radiated_power_density(deuterium_adas_data, electron_density, electron_temp, ion_density):
    """Calculate the hydrogen radiated power density."""
    deuterium_adas_data = item(deuterium_adas_data)
    return deuterium_adas_data.radiative_power_coeff.eval(electron_density, electron_temp) * ion_density * electron_density


@declare_algorithm(return_keys=["impurity_radiated_power_density"])
def calc_impurity_radiated_power_density(impurity_adas_data, electron_density, electron_temp, seed_impurity_concentration):
    """Calculate the impurity radiated power density."""
    impurity_adas_data = item(impurity_adas_data)
    return (
        impurity_adas_data.radiative_power_coeff.eval(electron_density, electron_temp) * seed_impurity_concentration * electron_density**2
    )


@declare_algorithm(return_keys=["convective_q_parallel", "conductive_q_parallel"])
def calc_convective_and_conductive_q_parallel(q_parallel_profile, electron_density, electron_temp, average_ion_mass, ion_velocity):
    """Calculate the convected and conducted heat fluxes."""
    convective_q_parallel = (
        -(5.0 * electron_density * electron_temp + 0.5 * average_ion_mass * electron_density * ion_velocity**2) * ion_velocity
    )
    conductive_q_parallel = q_parallel_profile - convective_q_parallel
    return convective_q_parallel, conductive_q_parallel


@declare_algorithm(
    return_keys=[
        "s_parallel_at_cc_interface",
        "electron_density_at_cc_interface",
        "electron_temp_at_cc_interface",
        "q_parallel_at_cc_interface",
    ]
)
def calc_values_at_cc_interface(
    q_parallel_profile,
    conductive_q_parallel,
    s_parallel,
    electron_density,
    electron_temp,
    model_success,
    conducted_fraction_at_cc_interface=0.99,
):
    """Calculate the density, temp and heat flux at the cc interface, where conduction carries conducted_fraction_at_cc_interface of the heat flux."""
    cc_index = np.abs((conductive_q_parallel / q_parallel_profile).fillna(0.0) - conducted_fraction_at_cc_interface).argmin(
        dim="dim_s_parallel"
    )

    s_parallel_at_cc_interface = s_parallel.isel(dim_s_parallel=cc_index)
    electron_density_at_cc_interface = electron_density.isel(dim_s_parallel=cc_index)
    electron_temp_at_cc_interface = electron_temp.isel(dim_s_parallel=cc_index)
    q_parallel_at_cc_interface = q_parallel_profile.isel(dim_s_parallel=cc_index)

    return (
        s_parallel_at_cc_interface.where(model_success),
        electron_density_at_cc_interface.where(model_success),
        electron_temp_at_cc_interface.where(model_success),
        q_parallel_at_cc_interface.where(model_success),
    )


@declare_algorithm(return_keys=["SOL_power_loss_fraction_in_cc"])
def calc_SOL_power_loss_fraction_in_cc(target_q_parallel, q_parallel_at_cc_interface):
    """Calculate the power loss in the cc region."""
    return 1.0 - target_q_parallel / q_parallel_at_cc_interface


@declare_algorithm(return_keys=["SOL_momentum_loss_fraction_in_cc"])
def calc_SOL_momentum_loss_fraction_in_cc(
    target_electron_density, target_electron_temp, electron_density_at_cc_interface, electron_temp_at_cc_interface
):
    """Calculate the momentum loss in the cc region."""
    return 1.0 - (2.0 * target_electron_density * target_electron_temp) / (electron_density_at_cc_interface * electron_temp_at_cc_interface)


@declare_algorithm(return_keys=["electron_temp_ratio_in_cc"])
def calc_electron_temp_ratio_in_cc(electron_temp_at_cc_interface, target_electron_temp):
    """Calculate the ratio of the electron temp at the convection-conduction boundary and at the target."""
    return target_electron_temp / electron_temp_at_cc_interface


@declare_algorithm(return_keys=["electron_density_ratio_in_cc"])
def calc_electron_density_ratio_in_cc(electron_density_at_cc_interface, target_electron_density):
    """Calculate the ratio of the electron density at the convection-conduction boundary and at the target."""
    return target_electron_density / electron_density_at_cc_interface
