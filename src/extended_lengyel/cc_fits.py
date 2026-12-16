"""Losses across the cc region (the convection layer between the target and the cc interface), from fits to the Kallenbach model."""

from cfspopcon import declare_algorithm
from cfspopcon.unit_handling import ureg, wraps_ufunc

from .iterative_solver.physics import calc_cc_interface_temp, calc_cc_losses


@declare_algorithm(return_keys=["SOL_momentum_loss_fraction"])
@wraps_ufunc(
    input_units=dict(target_electron_temp=ureg.eV),
    return_units=dict(SOL_momentum_loss_fraction=ureg.dimensionless),
    vectorize=False,
)
def calc_SOL_momentum_loss_fraction_from_kallenbach_fit(target_electron_temp):
    """Calculate the momentum loss function, from a fit to the Kallenbach model."""
    return calc_cc_losses(target_electron_temp).momentum


@declare_algorithm(return_keys=["SOL_power_loss_fraction_in_cc"])
@wraps_ufunc(
    input_units=dict(target_electron_temp=ureg.eV),
    return_units=dict(SOL_power_loss_fraction_in_cc=ureg.dimensionless),
    vectorize=False,
)
def calc_SOL_power_loss_fraction_in_cc_from_kallenbach_fit(target_electron_temp):
    """Calculate the fraction of power lost in the cc region, from a fit to the Kallenbach model."""
    return calc_cc_losses(target_electron_temp).power


@declare_algorithm(return_keys=["electron_temp_at_cc_interface"])
@wraps_ufunc(
    input_units=dict(target_electron_temp=ureg.eV),
    return_units=dict(electron_temp_at_cc_interface=ureg.eV),
    vectorize=False,
)
def calc_electron_temp_at_cc_interface_from_kallenbach_fit(target_electron_temp):
    """Calculate the electron_temp at the convection-conduction boundary, from fits to the Kallenbach model results."""
    return calc_cc_interface_temp(target_electron_temp, calc_cc_losses(target_electron_temp))


@declare_algorithm(return_keys=["electron_density_at_cc_interface"])
@wraps_ufunc(
    input_units=dict(target_electron_temp=ureg.eV, target_electron_density=ureg.m**-3),
    return_units=dict(electron_density_at_cc_interface=ureg.m**-3),
    vectorize=False,
)
def calc_electron_density_at_cc_interface_from_kallenbach_fit(target_electron_temp, target_electron_density):
    """Calculate the electron_density at the convection-conduction boundary, from fits to the Kallenbach model results."""
    return target_electron_density / calc_cc_losses(target_electron_temp).density


@declare_algorithm(return_keys=["q_parallel_at_cc_interface"])
def calc_q_parallel_at_cc_interface(target_q_parallel, SOL_power_loss_fraction_in_cc):
    """Calculate q_parallel at the cc interface from the target heat flux and the cc power loss."""
    q_parallel_at_cc_interface = target_q_parallel / (1 - SOL_power_loss_fraction_in_cc)

    return q_parallel_at_cc_interface


@declare_algorithm(return_keys=["s_parallel_at_cc_interface"])
def ignore_s_parallel_width_for_cc_interface():
    """Ignore the width of the cc region."""
    s_parallel_at_cc_interface = 0.0 * ureg.m
    return s_parallel_at_cc_interface
