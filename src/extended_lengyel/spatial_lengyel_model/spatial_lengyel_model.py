"""Run the spatial Lengyel model from the target to the upstream point (usually OMP)."""

from typing import Literal

from cfspopcon import CompositeAlgorithm, declare_algorithm
from cfspopcon.unit_handling import ureg, wraps_ufunc

from ..iterative_solver.physics import calc_goldston_heat_conductivity_reduction_factor
from .spatial_lengyel_integration import integrate_spatial_lengyel
from .spatial_lengyel_ode import adas_radiated_power_coefficient


@declare_algorithm(
    return_keys=[
        "divertor_entrance_q_parallel",
        "divertor_entrance_electron_density",
        "divertor_entrance_electron_temp",
        "q_parallel",
        "separatrix_electron_density",
        "separatrix_electron_temp",
    ]
)
@wraps_ufunc(
    input_units=dict(
        electron_density_at_cc_interface=ureg.m**-3,
        electron_temp_at_cc_interface=ureg.eV,
        q_parallel_at_cc_interface=ureg.W / ureg.m**2,
        seed_impurity_concentration=ureg.dimensionless,
        kappa_e0=ureg.W / (ureg.m * ureg.eV**3.5),
        z_effective=ureg.dimensionless,
        heat_flux_broadening_factor=ureg.dimensionless,
        s_parallel_at_cc_interface=ureg.m,
        divertor_parallel_length=ureg.m,
        parallel_connection_length=ureg.m,
        impurity_adas_data=None,
        toroidal_flux_expansion=ureg.dimensionless,
        flux_expansion_upstream_to_xpoint=ureg.dimensionless,
        assume_point_heat_source_for_divertor=None,
        assume_point_heat_source_for_main_chamber=None,
        ode_method=None,
        ode_rtol=None,
        ode_atol=None,
    ),
    return_units=dict(
        divertor_entrance_q_parallel=ureg.W * ureg.m**-2,
        divertor_entrance_electron_density=ureg.m**-3,
        divertor_entrance_electron_temp=ureg.eV,
        q_parallel=ureg.W * ureg.m**-2,
        separatrix_electron_density=ureg.m**-3,
        separatrix_electron_temp=ureg.eV,
    ),
    output_core_dims=(
        (),
        (),
        (),
        (),
        (),
        (),
    ),
)
def run_spatial_lengyel_model(
    electron_density_at_cc_interface,
    electron_temp_at_cc_interface,
    q_parallel_at_cc_interface,
    seed_impurity_concentration,
    kappa_e0,
    z_effective,
    heat_flux_broadening_factor,
    s_parallel_at_cc_interface,
    divertor_parallel_length,
    parallel_connection_length,
    impurity_adas_data,
    toroidal_flux_expansion=1.0,
    flux_expansion_upstream_to_xpoint=1.0,
    assume_point_heat_source_for_divertor: bool = True,
    assume_point_heat_source_for_main_chamber: bool = True,
    ode_method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "BDF",
    ode_rtol: float = 1e-3,
    ode_atol: float = 1e-6,
):
    """Integrate the Lengyel model along a fieldline."""
    heat_conductivity_factor = kappa_e0 / calc_goldston_heat_conductivity_reduction_factor(z_effective)
    result = integrate_spatial_lengyel(
        electron_density_at_cc_interface=electron_density_at_cc_interface,
        electron_temp_at_cc_interface=electron_temp_at_cc_interface,
        q_parallel_at_cc_interface=q_parallel_at_cc_interface,
        radiated_power_coefficient=adas_radiated_power_coefficient(impurity_adas_data, seed_impurity_concentration),
        divertor_heat_conductivity_factor=heat_conductivity_factor,
        upstream_heat_conductivity_factor=heat_conductivity_factor,
        heat_flux_broadening_factor=heat_flux_broadening_factor,
        s_parallel_at_cc_interface=s_parallel_at_cc_interface,
        divertor_parallel_length=divertor_parallel_length,
        parallel_connection_length=parallel_connection_length,
        toroidal_flux_expansion=toroidal_flux_expansion,
        flux_expansion_upstream_to_xpoint=flux_expansion_upstream_to_xpoint,
        ode_method=ode_method,
        ode_rtol=ode_rtol,
        ode_atol=ode_atol,
        assume_point_heat_source_for_divertor=assume_point_heat_source_for_divertor,
        assume_point_heat_source_for_main_chamber=assume_point_heat_source_for_main_chamber,
    )
    return (
        result.divertor_entrance_q_parallel,
        result.divertor_entrance_electron_density,
        result.divertor_entrance_electron_temp,
        result.q_parallel,
        result.separatrix_electron_density,
        result.separatrix_electron_temp,
    )


initialize_spatial_lengyel_model = CompositeAlgorithm.declare(
    [
        "read_impurity_adas_data",
        "calc_parallel_to_perp_factor",
        "calc_target_q_parallel",
        "calc_sound_speed_at_target",
        "calc_target_electron_density",
        "calc_z_effective_at_reference_temperature",
        "calc_kappa_e0",
        "calc_electron_temp_at_cc_interface_from_kallenbach_fit",
        "calc_electron_density_at_cc_interface_from_kallenbach_fit",
        "calc_SOL_power_loss_fraction_in_cc_from_kallenbach_fit",
        "calc_q_parallel_at_cc_interface",
        "ignore_s_parallel_width_for_cc_interface",
    ],
    name="initialize_spatial_lengyel_model",
)

postprocess_spatial_lengyel_model = CompositeAlgorithm.declare(
    [
        "calc_SOL_momentum_loss_fraction_from_kallenbach_fit",
        "calc_SOL_power_loss_fraction",
    ],
    name="postprocess_spatial_lengyel_model",
)

spatial_lengyel_model = CompositeAlgorithm.declare(
    [
        "initialize_spatial_lengyel_model",
        "run_spatial_lengyel_model",
        "postprocess_spatial_lengyel_model",
    ],
    name="spatial_lengyel_model",
)
