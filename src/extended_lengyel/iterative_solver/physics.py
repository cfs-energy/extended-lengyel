"""Pure physics step functions shared by the extended Lengyel model variants.

All functions operate on unitless magnitudes: SI units except electron temperatures in
electron-volts, electron densities in 10^20 m^-3 (n20) and ion masses in amu
(unless noted otherwise in the docstring).
"""

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
from numpy.typing import NDArray

from scipy.interpolate import splev

from .constants import (
    DENSITY_LOSS_FIT,
    MOMENTUM_LOSS_FIT,
    POWER_LOSS_FIT,
    amu_to_kg,
    boltzmann_constant,
    elementary_charge,
    eV_to_J,
    kappa_e0,
    mu_0,
    n20_to_m3,
)

if TYPE_CHECKING:
    from .solver import ModelInputs


# Prefactor of the SepOS "v2" alpha_t, for n in m^-3, T in eV, R in m and a deuterium (A = 2) plasma.
ALPHA_T_PREFACTOR = 3.1e-18


def calc_alpha_t(
    separatrix_electron_density: float,
    separatrix_electron_temp: float,
    cylindrical_safety_factor: float,
    major_radius: float,
    average_ion_mass: float,
    z_effective: float,
) -> float:
    """Calculate the turbulence parameter alpha_t = 3.1e-18 sqrt(2/A) R q_cyl^2 n Z_eff / T^2.

    The simplified form matching SepOS "v2": the shape of :cite:`Eich_2021` eq 1 with the SepOS prefactor and a
    sqrt(2/A) mass scaling (alpha_t ~ nu_ei / c_s), not the first-principles :cite:`Eich_2020` eq 9.

    For separatrix electron density in per-cubic-metre, separatrix electron temp in electron-volts,
    major radius in metres, average ion mass A in amu, and all other inputs dimensionless.
    """
    return (
        ALPHA_T_PREFACTOR
        * np.sqrt(2.0 / average_ion_mass)
        * major_radius
        * cylindrical_safety_factor**2
        * separatrix_electron_density
        * z_effective
        / separatrix_electron_temp**2
    )


def relax(new_value: float, prev_value: float, relaxation_factor: float = 0.4) -> float:
    """Blend a new iterate with the previous one to stabilize fixed-point iteration."""
    return relaxation_factor * new_value + (1 - relaxation_factor) * prev_value


def temperature_fit_function(target_electron_temp, amplitude, width, shape):
    """A general form for functions in terms of the electron temperature at the target.

    Equation 33 from Stangeby, 2018, PPCF 60 044022
    """
    return 1.0 - amplitude * np.power(1.0 - np.exp(-target_electron_temp / width), shape)


@dataclass(frozen=True)
class CCLossVariables:
    """Momentum, power and density loss fractions in the cc region (the convection layer)."""

    momentum: float
    power: float
    density: float


def calc_cc_losses(target_electron_temp: float) -> CCLossVariables:
    """Evaluate the three cc-region loss functions at the given target electron temperature (eV)."""
    return CCLossVariables(
        momentum=temperature_fit_function(target_electron_temp, **MOMENTUM_LOSS_FIT),
        power=temperature_fit_function(target_electron_temp, **POWER_LOSS_FIT),
        density=temperature_fit_function(target_electron_temp, **DENSITY_LOSS_FIT),
    )


def calc_cc_interface_temp(target_electron_temp: float, losses: CCLossVariables) -> float:
    """Calculate the electron temperature at the convection-conduction interface (eV)."""
    return target_electron_temp / ((1.0 - losses.momentum) / (2.0 * losses.density))


@dataclass(frozen=True)
class GeometryVariables:
    """Loop-invariant magnetic field and geometry quantities."""

    separatrix_average_poloidal_field: float
    cylindrical_safety_factor: float
    fieldline_pitch_at_omp: float
    fraction_of_power_entering_flux_tube: float
    ratio_of_upstream_to_average_lambda_q: float
    parallel_to_perp_factor: float


def calc_upstream_toroidal_field(magnetic_field_on_axis, major_radius, minor_radius):
    """Calculate the toroidal field at the outboard midplane, B_t0 * R / (R + a), for floats or quantities."""
    return magnetic_field_on_axis * (major_radius / (major_radius + minor_radius))


@dataclass(frozen=True)
class PoloidalFieldVariables:
    """Upstream and separatrix-average poloidal field (T) and the cylindrical safety factor."""

    upstream_poloidal_field: float
    separatrix_average_poloidal_field: float
    cylindrical_safety_factor: float


def calc_poloidal_field_and_safety_factor(
    magnetic_field_on_axis: float,
    major_radius: float,
    minor_radius: float,
    elongation_psi95: float,
    triangularity_psi95: float,
    plasma_current: float,
    ratio_of_upstream_to_average_poloidal_field: float,
) -> PoloidalFieldVariables:
    """Calculate the poloidal field and cylindrical safety factor, for the field in T, lengths in m and current in A."""
    shaping_factor = np.sqrt((1.0 + elongation_psi95**2 * (1.0 + 2.0 * triangularity_psi95**2 - 1.2 * triangularity_psi95**3)) / 2.0)
    poloidal_circumference = 2.0 * np.pi * minor_radius * shaping_factor

    separatrix_average_poloidal_field = mu_0 * plasma_current / poloidal_circumference
    upstream_poloidal_field = ratio_of_upstream_to_average_poloidal_field * separatrix_average_poloidal_field

    cylindrical_safety_factor = magnetic_field_on_axis / separatrix_average_poloidal_field * minor_radius / major_radius * shaping_factor

    return PoloidalFieldVariables(
        upstream_poloidal_field=upstream_poloidal_field,
        separatrix_average_poloidal_field=separatrix_average_poloidal_field,
        cylindrical_safety_factor=cylindrical_safety_factor,
    )


def calc_flux_tube_geometry(p: "ModelInputs") -> GeometryVariables:
    """Calculate the loop-invariant magnetic field and geometry quantities from the model inputs."""
    upstream_toroidal_field = calc_upstream_toroidal_field(p.magnetic_field_on_axis, p.major_radius, p.minor_radius)
    poloidal_field = calc_poloidal_field_and_safety_factor(
        p.magnetic_field_on_axis,
        p.major_radius,
        p.minor_radius,
        p.elongation_psi95,
        p.triangularity_psi95,
        p.plasma_current,
        p.ratio_of_upstream_to_average_poloidal_field,
    )
    upstream_poloidal_field = poloidal_field.upstream_poloidal_field
    separatrix_average_poloidal_field = poloidal_field.separatrix_average_poloidal_field
    cylindrical_safety_factor = poloidal_field.cylindrical_safety_factor

    fieldline_pitch_at_omp = np.sqrt(upstream_toroidal_field**2 + upstream_poloidal_field**2) / upstream_poloidal_field

    fraction_of_power_entering_flux_tube = p.fraction_of_power_in_first_lambda_q * p.fraction_of_P_SOL_to_divertor

    ratio_of_upstream_to_average_lambda_q = (
        p.ratio_of_upstream_to_average_poloidal_field * (p.major_radius + p.minor_radius) / p.major_radius
    )

    return GeometryVariables(
        separatrix_average_poloidal_field=separatrix_average_poloidal_field,
        cylindrical_safety_factor=cylindrical_safety_factor,
        fieldline_pitch_at_omp=fieldline_pitch_at_omp,
        fraction_of_power_entering_flux_tube=fraction_of_power_entering_flux_tube,
        ratio_of_upstream_to_average_lambda_q=ratio_of_upstream_to_average_lambda_q,
        parallel_to_perp_factor=np.sin(p.target_angle_of_incidence),
    )


def _z_terms(p: "ModelInputs") -> tuple:
    """Per species (spline_coeffs, ext, weight) of the seed and fixed mean-charge splines, cached on the integral (the xarray weights are too slow per call)."""
    terms = []
    for mean_charge, integral in (
        (p.seed_impurity_mean_charge, p.seed_impurity_radiation_integral),
        (p.fixed_impurity_mean_charge, p.fixed_impurity_radiation_integral),
    ):
        cached = integral._z_terms_cache
        if cached is None or cached[0] is not mean_charge:
            species_terms = tuple(
                (mean_charge.spline_coeffs[species], mean_charge.spline_ext, float(weight))
                for species, weight in zip(mean_charge.species, integral.weights.values, strict=True)
            )
            cached = (mean_charge, species_terms)
            integral._z_terms_cache = cached
        terms.append(cached[1])
    return tuple(terms)


@overload
def calc_z_effective_at_temperature(
    seed_impurity_concentration: float,
    electron_temp_eV: float,
    p: "ModelInputs",
    starting_z_effective: float = ...,
    enrichment_factor: float = ...,
) -> float: ...
@overload
def calc_z_effective_at_temperature(
    seed_impurity_concentration: float,
    electron_temp_eV: NDArray[np.float64],
    p: "ModelInputs",
    starting_z_effective: float = ...,
    enrichment_factor: float = ...,
) -> NDArray[np.float64]: ...
def calc_z_effective_at_temperature(
    seed_impurity_concentration: float,
    electron_temp_eV: float | NDArray[np.float64],
    p: "ModelInputs",
    starting_z_effective: float = 1.0,
    enrichment_factor: float = 1.0,
) -> float | NDArray[np.float64]:
    """Z_eff of the background plus seed and fixed impurities, from their mean charge at ``electron_temp_eV``.

    Seed concentration is ``seed_impurity_concentration``, fixed is 1; both are divided by ``enrichment_factor``, so passing
    ``p.divertor_enrichment_factor`` gives the upstream Z_eff and the default 1.0 the divertor Z_eff. A scalar temperature returns a 0-d array.
    """
    z_effective = np.full(np.shape(electron_temp_eV), starting_z_effective, dtype=float)
    for species_terms, concentration in zip(_z_terms(p), (seed_impurity_concentration, 1.0), strict=True):
        for spline_coeffs, ext, weight in species_terms:
            mean_z = splev(electron_temp_eV, spline_coeffs, ext=ext)
            z_effective += mean_z * (mean_z - 1.0) * (concentration * weight / enrichment_factor)
    return z_effective


def calc_lambda_q(separatrix_electron_temp: float, alpha_t: float, geo: GeometryVariables, p: "ModelInputs", clamp_alpha_t: bool) -> float:
    """Calculate the outboard-midplane heat-flux width lambda_q (m) from the Eich 2020 alpha_t scaling."""
    separatrix_average_rho_s_pol = (
        np.sqrt(separatrix_electron_temp * p.average_ion_mass)
        / geo.separatrix_average_poloidal_field
        * np.sqrt(amu_to_kg / elementary_charge)
    )  # in metres, for Te in eV, mi in amu and B0 in T

    if clamp_alpha_t:
        alpha_t = np.maximum(alpha_t, 0.0)
    separatrix_average_lambda_Te = 2.1 * (1 + 2.1 * alpha_t**1.7) * separatrix_average_rho_s_pol
    separatrix_average_lambda_q = 2.0 / 7.0 * separatrix_average_lambda_Te

    return separatrix_average_lambda_q / geo.ratio_of_upstream_to_average_lambda_q  # in metres


def calc_q_parallel(lambda_q_outboard_midplane: float, geo: GeometryVariables, p: "ModelInputs") -> float:
    """Calculate the parallel heat flux entering the flux tube of width lambda_q (m)."""
    return (
        p.power_crossing_separatrix
        * geo.fraction_of_power_entering_flux_tube
        / (2.0 * np.pi * (p.major_radius + p.minor_radius) * lambda_q_outboard_midplane)
        * geo.fieldline_pitch_at_omp
    )  # in watts per metres-squared


def calc_goldston_heat_conductivity_reduction_factor(z_effective: float) -> float:
    """Calculate the Z_eff correction to the Spitzer-Harm electron heat conductivity, kappa = kappa_e0 / factor.

    Equation 10 from Brown and Goldston, 2021, NME 27 101002
    """
    return 0.672 + 0.076 * np.sqrt(z_effective) + 0.252 * z_effective


def calc_reduced_electron_heat_conductivity(z_effective: float) -> float:
    """Calculate kappa_e0 / heat_conductivity_reduction_factor, the conductivity in the conduction integral and the Lengyel power balance."""
    return kappa_e0 / calc_goldston_heat_conductivity_reduction_factor(z_effective)


class UniformHeatEntryWarning(UserWarning):
    """t_B uses a uniform-entry weight that is exact only without radiation."""


@dataclass(frozen=True)
class HeatEntryVariables:
    """Every quantity that depends on how heat enters one conduction leg."""

    conduction_prefactor: float
    source_shape: Literal["none", "uniform"]

    def mean_square_flux_weight(self, field_at_full_flux, field_at_zero_flux):
        """Return the leg's t_B relative to a point source, given the field where q/B is full and where it reaches zero.

        Derived in docs/derivations/flux_expansion.md.
        """
        if self.source_shape == "none":
            return 1.0
        return (3.0 * field_at_full_flux + field_at_zero_flux) / (6.0 * (field_at_full_flux + field_at_zero_flux))


def heat_entry_profile(assume_point_heat_source: bool) -> HeatEntryVariables:
    """Return the heat-entry profile of one conduction leg; every 7/2 vs 7/4 factor comes from here.

    True is a point source (7/2), False is uniform entry along the leg (7/4, exact only in a uniform field).
    Derived in docs/derivations/flux_expansion.md.
    """
    if assume_point_heat_source:
        return HeatEntryVariables(conduction_prefactor=3.5, source_shape="none")
    return HeatEntryVariables(conduction_prefactor=1.75, source_shape="uniform")


def calc_temperature_at_xlgl_points(
    electron_temp_at_cc_interface: float,
    q_parallel: float,
    divertor_heat_conductivity_factor: float,
    upstream_heat_conductivity_factor: float,
    p: "ModelInputs",
) -> tuple[float, float]:
    """Integrate the conduction equation to get the divertor entrance and separatrix electron temperatures (eV).

    Args:
        electron_temp_at_cc_interface: electron temperature at the convection-conduction interface (eV).
        q_parallel: parallel heat flux entering the flux tube (W/m^2).
        divertor_heat_conductivity_factor: heat-conductivity factor (kappa_e0/heat_conductivity_reduction_factor) for the
            cc->divertor (divertor) leg, from the divertor Z_eff.
        upstream_heat_conductivity_factor: heat-conductivity factor (kappa_e0/heat_conductivity_reduction_factor) for the
            divertor->upstream (main-chamber) leg, from the upstream Z_eff.
        p: model inputs (connection lengths, SOL conduction fraction, heat-flux broadening,
            flux-expansion field ratios, per-leg heat-entry switches).

    Each leg's conduction prefactor comes from ``heat_entry_profile``, and its flux from the leg-mean field
    ratio; both are derived in docs/derivations/flux_expansion.md.
    """
    # Leg-mean of B / B_u, for B linear in s; 1 at the default ratios.
    fx_t, fx_xpt = 1.0 / p.toroidal_flux_expansion, 1.0 / p.flux_expansion_upstream_to_xpoint  # B_t/B_u, B_xpt/B_u
    cc_div_flux_expansion_factor = 0.5 * (fx_t + fx_xpt)
    div_u_flux_expansion_factor = 0.5 * (fx_xpt + 1.0)
    divertor_prefactor = heat_entry_profile(p.assume_point_heat_source_for_divertor).conduction_prefactor
    main_chamber_prefactor = heat_entry_profile(p.assume_point_heat_source_for_main_chamber).conduction_prefactor

    divertor_entrance_electron_temp = (
        electron_temp_at_cc_interface**3.5
        + divertor_prefactor
        * p.SOL_conduction_fraction
        * q_parallel
        / p.heat_flux_broadening_factor
        * cc_div_flux_expansion_factor
        * p.divertor_parallel_length
        / divertor_heat_conductivity_factor
    ) ** (2.0 / 7.0)

    separatrix_electron_temp = (
        divertor_entrance_electron_temp**3.5
        + main_chamber_prefactor
        * p.SOL_conduction_fraction
        * q_parallel
        * div_u_flux_expansion_factor
        * (p.parallel_connection_length - p.divertor_parallel_length)
        / upstream_heat_conductivity_factor
    ) ** (2.0 / 7.0)

    return divertor_entrance_electron_temp, separatrix_electron_temp


def calc_separatrix_total_pressure_from_upstream_state(
    separatrix_electron_density: float, separatrix_electron_temp: float, p: "ModelInputs"
) -> float:
    """Calculate the separatrix total pressure in Pascals, for density in n20 and temperature in eV."""
    return (
        (1.0 + p.separatrix_mach_number**2)
        * separatrix_electron_density
        * separatrix_electron_temp
        * (1.0 + p.separatrix_ratio_of_ion_to_electron_temp / p.separatrix_ratio_of_electron_to_ion_density)
    ) * (n20_to_m3 * elementary_charge)  # in Pascals


def calc_target_electron_temp_basic(q_parallel: float, separatrix_total_pressure: float, p: "ModelInputs") -> float:
    """Calculate the basic two-point-model target electron temperature (eV), before loss corrections."""
    return (
        ((8.0 * p.average_ion_mass / p.sheath_heat_transmission_factor**2) * (q_parallel**2 / separatrix_total_pressure**2))
        * amu_to_kg
        / elementary_charge
    )


def calc_f_other(p: "ModelInputs") -> float:
    """Calculate the combined target-condition correction factor for the two-point model."""
    tau_over_z = p.target_ratio_of_ion_to_electron_temp / p.target_ratio_of_electron_to_ion_density
    a = 1.0 + p.target_ion_adiabatic_index * tau_over_z  # c_s^2 = a e T_e / m
    b = 1.0 + tau_over_z  # p_t = n e T_e (b + a M^2), from the pressure balance (Stangeby 2018 eq 20 when a = b)
    m2 = p.target_mach_number**2
    return (b + a * m2) ** 2 / (8.0 * a * m2) * p.toroidal_flux_expansion**-2


@dataclass(frozen=True)
class LengyelIntegralVariables:
    """Radiated-power integrals for the seed (Ls) and fixed (Lf) impurities between temperature points."""

    Ls_cc_div: float
    Ls_div_u: float
    Lf_cc_div: float
    Lf_div_u: float


def calc_lengyel_integrals(
    electron_temp_at_cc_interface: float,
    divertor_entrance_electron_temp: float,
    separatrix_electron_temp: float,
    p: "ModelInputs",
) -> LengyelIntegralVariables:
    """Evaluate the Lengyel radiated-power integrals between the cc-interface, divertor entrance and separatrix temperatures."""
    T_cc, T_div, T_u = electron_temp_at_cc_interface, divertor_entrance_electron_temp, separatrix_electron_temp

    return LengyelIntegralVariables(
        # Seed impurities
        Ls_cc_div=p.seed_impurity_radiation_integral.unitless_eval(T_cc, T_div) * n20_to_m3**2,
        Ls_div_u=p.seed_impurity_radiation_integral.unitless_eval(T_div, T_u) * n20_to_m3**2,
        # Fixed impurities
        Lf_cc_div=p.fixed_impurity_radiation_integral.unitless_eval(T_cc, T_div) * n20_to_m3**2,
        Lf_div_u=p.fixed_impurity_radiation_integral.unitless_eval(T_div, T_u) * n20_to_m3**2,
    )


def calc_tB(
    q_parallel: float,
    k_base: float,
    upstream_heat_conductivity_factor: float,
    Lint_div_u: float,
    divertor_enrichment_factor: float,
    toroidal_flux_expansion: float,
    flux_expansion_upstream_to_xpoint: float,
    assume_point_heat_source_for_divertor: bool = True,
    assume_point_heat_source_for_main_chamber: bool = True,
) -> float:
    """Calculate the magnetic-flux-expansion correction t_B for the Lengyel power balance.

    ``t_B = - integral (q_parallel**2 / B) dB`` is the term of Moulton et al. 2021 (NF 61 046029,
    eqs 10-11); it enters the upstream balance as ``q_||u^2 - b_q^2 q_cc^2 + 2 t_B``. The closed form
    used here and its assumptions are derived in docs/derivations/flux_expansion.md.

    Args:
        q_parallel: upstream parallel heat flux q_||u (W/m^2).
        k_base: ``2 * separatrix_electron_density**2 * separatrix_electron_temp**2`` (density in n20).
        upstream_heat_conductivity_factor: kappa_e0/heat_conductivity_reduction_factor for the div->upstream leg (upstream Z_eff).
        Lint_div_u: impurity-weighted (seed + fixed) radiation integral over the div->upstream leg.
        divertor_enrichment_factor: divertor enrichment f_enrich.
        toroidal_flux_expansion: upstream/target field-strength ratio B_u/B_t (= R_t/R_u).
        flux_expansion_upstream_to_xpoint: upstream/X-point field-strength ratio B_u/B_xpt.
        assume_point_heat_source_for_divertor: heat-entry switch for the cc->div leg (see ``heat_entry_profile``).
        assume_point_heat_source_for_main_chamber: heat-entry switch for the div->u leg. Uniform entry on a leg
            whose field varies emits ``UniformHeatEntryWarning``.

    Returns:
        The flux-expansion correction t_B (W^2/m^4) for the ``q_||u^2 - b_q^2 q_cc^2 + 2 t_B``
        numerator; zero when both field ratios are 1.0.
    """
    q_parallel_squared = q_parallel**2
    # Upstream-referenced X-point heat flux from the divertor->upstream radiation.
    qxpt_up_squared = max(q_parallel_squared - k_base * upstream_heat_conductivity_factor * Lint_div_u / divertor_enrichment_factor, 0.0)
    mean_q2_div_u = 0.5 * (qxpt_up_squared + q_parallel_squared)

    fx_t, fx_xpt = 1.0 / toroidal_flux_expansion, 1.0 / flux_expansion_upstream_to_xpoint  # B_t/B_u, B_xpt/B_u
    divertor = heat_entry_profile(assume_point_heat_source_for_divertor)
    main_chamber = heat_entry_profile(assume_point_heat_source_for_main_chamber)
    for profile, field_changes, leg in ((divertor, fx_t != fx_xpt, "divertor"), (main_chamber, fx_xpt != 1.0, "main-chamber")):
        if profile.source_shape != "none" and np.any(field_changes):
            warnings.warn(
                f"Uniform heat entry on the {leg} leg with a varying field: t_B uses the uniform-entry weight "
                "(3 B_full + B_zero) / (6 (B_full + B_zero)), exact without radiation and approximate with it.",
                UniformHeatEntryWarning,
                stacklevel=2,
            )
    return mean_q2_div_u * main_chamber.mean_square_flux_weight(fx_xpt, 1.0) * 0.5 * (
        fx_xpt**2 - 1.0
    ) + qxpt_up_squared * divertor.mean_square_flux_weight(fx_t, fx_xpt) * 0.5 * (fx_t**2 - fx_xpt**2)


def calc_ion_sound_speed(
    electron_temp: float,
    ion_to_electron_temp_ratio: float,
    electron_to_ion_density_ratio: float,
    average_ion_mass: float,
    ion_adiabatic_index: float = 1.0,
) -> float:
    """Calculate the sound speed sqrt((1 + gamma_i tau / z) e T_e / m) (m/s) for isothermal electrons and adiabatic ions.

    tau = T_i/T_e, z = n_e/n_i; gamma_i = 1 is Stangeby 2018 eqs 21-23, gamma_i = 3 the kinetic Bohm value (Stangeby 2000 eq 10.58).
    For T_e in eV and the fuel ion mass in amu.
    """
    return np.sqrt(
        (1.0 + ion_adiabatic_index * ion_to_electron_temp_ratio / electron_to_ion_density_ratio)
        * electron_temp
        * (eV_to_J / amu_to_kg)
        / average_ion_mass
    )


def calc_sheath_electron_density(
    target_q_parallel: float,
    target_electron_temp: float,
    sound_speed_at_target: float,
    sheath_heat_transmission_factor: float,
    target_mach_number: float = 1.0,
) -> float:
    """Calculate the target electron density (m^-3) from q = gamma T_e e n M c_s, for q in W/m^2, T in eV and c_s in m/s."""
    return target_q_parallel / (
        sheath_heat_transmission_factor * target_electron_temp * eV_to_J * target_mach_number * sound_speed_at_target
    )


def calc_sheath_electron_flux(target_electron_density, sound_speed_at_target, target_mach_number=1.0):
    """Calculate the parallel particle flux to the target, n_e,t M c_s,t."""
    return target_electron_density * target_mach_number * sound_speed_at_target


@dataclass(frozen=True)
class TargetVariables:
    """Target quantities derived from the target electron temperature and parallel heat flux."""

    target_electron_flux: float
    target_neutral_pressure: float
    heat_flux_perp_to_target: float


def calc_target_postprocessing(
    target_electron_temp: float, target_q_parallel: float, geo: GeometryVariables, p: "ModelInputs"
) -> TargetVariables:
    """Calculate the ion flux, divertor neutral pressure and perpendicular heat flux at the target.

    ``target_q_parallel`` is the actual parallel heat flux at the target sheath, already
    carrying the B_t/B_u field-strength amplification (applied in the solver), so it feeds the sheath
    relations directly.
    """
    sound_speed_at_target = calc_ion_sound_speed(
        target_electron_temp,
        p.target_ratio_of_ion_to_electron_temp,
        p.target_ratio_of_electron_to_ion_density,
        p.average_ion_mass,
        p.target_ion_adiabatic_index,
    )
    target_electron_density = calc_sheath_electron_density(
        target_q_parallel, target_electron_temp, sound_speed_at_target, p.sheath_heat_transmission_factor, p.target_mach_number
    )

    # From equation 57 of Body, Kallenbach and Eich, NF 2025
    neutral_flux_density_factor = np.sqrt(
        2.0 / (np.pi * p.ratio_of_molecular_to_ion_mass * p.average_ion_mass * p.wall_temperature)
    ) / np.sqrt(amu_to_kg * boltzmann_constant)  # (m**-2 / s) / Pa

    target_electron_flux = calc_sheath_electron_flux(target_electron_density, sound_speed_at_target, p.target_mach_number)  # m**-2 / s
    target_neutral_pressure = target_electron_flux * geo.parallel_to_perp_factor / neutral_flux_density_factor  # Pa

    heat_flux_perp_to_target = target_q_parallel * geo.parallel_to_perp_factor  # W/m^2

    return TargetVariables(
        target_electron_flux=target_electron_flux,
        target_neutral_pressure=target_neutral_pressure,
        heat_flux_perp_to_target=heat_flux_perp_to_target,
    )
