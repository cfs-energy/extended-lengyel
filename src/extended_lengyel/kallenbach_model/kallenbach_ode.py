"""Defines the main ODEs solved by the Kallenbach model."""

from ..atomic_data.adas import AtomicSpeciesAdasData
from ..iterative_solver.constants import eV_to_J
from ..iterative_solver.physics import calc_goldston_heat_conductivity_reduction_factor


def kallenbach_change_in_state_vector(
    _,
    state_vector,
    seed_impurity_concentration,
    kappa_e0,
    z_effective,
    average_ion_mass,
    franck_condon_neutral_velocity,
    hydrogen_effective_ionization_energy,
    deuterium_adas_data: AtomicSpeciesAdasData,
    impurity_adas_data: AtomicSpeciesAdasData,
):
    """Given a state vector, return the derivative of each element of the state vector w.r.t. s_parallel."""
    electron_density, ion_velocity, neutral_density, electron_temp, q_parallel_profile = state_vector

    convective_q_parallel = (
        -(5.0 * electron_density * (electron_temp * eV_to_J) + 0.5 * average_ion_mass * electron_density * ion_velocity**2) * ion_velocity
    )
    conductive_q_parallel = q_parallel_profile - convective_q_parallel

    ion_temp, ion_density = electron_temp, electron_density

    impurity_radiated_power_density = (
        impurity_adas_data.radiative_power_coeff.unitless_eval(electron_density, electron_temp)
        * seed_impurity_concentration
        * electron_density**2
    )
    ionization_rate = (
        deuterium_adas_data.ionization_rate.unitless_eval(electron_density, electron_temp) * electron_density * neutral_density
    )
    recombination_rate = (
        deuterium_adas_data.recombination_rate.unitless_eval(electron_density, electron_temp) * electron_density * ion_density
    )
    charge_exchange_rate = (
        deuterium_adas_data.charge_exchange_rate.unitless_eval(electron_density, electron_temp) * neutral_density * ion_density
    )

    change_in_parallel_heat_flux = (
        impurity_radiated_power_density
        + (ion_temp * eV_to_J) * charge_exchange_rate
        + (hydrogen_effective_ionization_energy * eV_to_J) * ionization_rate
    )

    change_in_neutral_density = (-ionization_rate + recombination_rate) / franck_condon_neutral_velocity

    heat_conductivity_reduction_factor = calc_goldston_heat_conductivity_reduction_factor(z_effective)
    electron_heat_conductivity = kappa_e0 / heat_conductivity_reduction_factor
    change_in_electron_temp = conductive_q_parallel / (electron_heat_conductivity * electron_temp**2.5)

    change_in_electron_density = (1 / (average_ion_mass * ion_velocity**2 - 2.0 * (electron_temp * eV_to_J))) * (
        average_ion_mass * ion_velocity * (2.0 * ionization_rate - recombination_rate + charge_exchange_rate)
        + 2 * electron_density * (change_in_electron_temp * eV_to_J)
    )

    change_in_ion_velocity = (1 / electron_density) * (ionization_rate - recombination_rate - ion_velocity * change_in_electron_density)

    return (
        change_in_electron_density,
        change_in_ion_velocity,
        change_in_neutral_density,
        change_in_electron_temp,
        change_in_parallel_heat_flux,
    )
