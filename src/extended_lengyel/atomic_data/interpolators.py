"""Radiation integrals and mean charge states for the seed and fixed impurity mixes of the Lengyel model.

A RadiationIntegralInterpolator returns sum_z w_z L_INT,z: w_z are the relative seed concentrations (scaled
by the solved f_seed) or the fixed concentrations. Derivation: docs/derivations/mixed_impurities.md.
"""

import xarray as xr
import numpy as np
from cfspopcon import declare_algorithm
from cfspopcon.named_options import AtomicSpecies
from cfspopcon.formulas.atomic_data import AtomicData
from cfspopcon.unit_handling import magnitude, ureg, wraps_ufunc, Unitfull, magnitude_in_units
from scipy.interpolate import InterpolatedUnivariateSpline, splev, splrep
from typing import Self, cast
from collections.abc import Callable
from cfspopcon.helpers import get_item as item, get_values as values
from ..config import setup_impurities
from .mavrin import MavrinData, SpeciesMavrinData


def _species_as_enum(species: str | AtomicSpecies):
    species = item(species)
    if isinstance(species, AtomicSpecies):
        return species
    else:
        return AtomicSpecies[species]


class RadiationIntegralInterpolator:
    """Weighted radiation integral sum_z c_z L_INT between two electron temperatures, for a set of impurities."""

    def __init__(
        self,
        impurity_species_list: xr.DataArray,
        impurity_weights_list: xr.DataArray,
        atomic_data: AtomicData | MavrinData | None,
        ne_tau: Unitfull = 0.5 * ureg.ms * ureg.n20,
        electron_density: Unitfull = 1.0 * ureg.n20,
        rtol_nearest: float = 1e-6,
    ) -> None:
        """Initializes a RadiationIntegralInterpolator from linked lists of impurity species and weights."""
        assert (np.ndim(impurity_species_list) == 1) and (np.ndim(impurity_weights_list) == 1)
        assert len(impurity_species_list) == len(impurity_weights_list)

        self.species = values(impurity_species_list.dropna(dim="dim_species"))
        self.weights = impurity_weights_list.dropna(dim="dim_species")
        self.is_empty = len(self.species) == 0
        self._z_terms_cache: tuple | None = None  # filled by iterative_solver.physics._z_terms
        # Per-species weights as plain arrays: an xarray .sel per species per call dominated the solve time.
        self._weight_values = {species: self.weights.sel(dim_species=species).values for species in self.species}

        self.integrators = dict()
        for species in self.species:
            self.integrators[species] = self.build_L_int_integrator(
                species_atomic_data=item(atomic_data).datasets[_species_as_enum(species)],
                electron_density=electron_density,
                ne_tau=ne_tau,
                rtol_nearest=rtol_nearest,
            )

    def __call__(self, start_temp: Unitfull, stop_temp: Unitfull, **kwargs) -> Unitfull:
        """Return the weighted L_INT, handling input and output units.

        N.b. this is equivalent to sum_z (c_z L_INT).
        """
        return self._inner(start_temp, stop_temp, integrator_method="__call__", **kwargs)

    def unitless_eval(self, start_temp: Unitfull, stop_temp: Unitfull, **kwargs) -> float:
        """Return the weighted L_INT, without handling input and output units.

        N.b. this is equivalent to sum_z (c_z L_INT).
        """
        return cast("float", self._inner(start_temp, stop_temp, integrator_method="unitless_func", **kwargs))  # scalar inputs give a float

    def _inner(self, start_temp: Unitfull, stop_temp: Unitfull, integrator_method: str, allow_negative: bool = False) -> Unitfull:
        """Common function for unitless and unit-aware eval."""
        if not (allow_negative):
            stop_temp = np.maximum(stop_temp, start_temp)

        if integrator_method == "unitless_func":
            weighted_L_INT = 0.0
        else:
            weighted_L_INT = 0.0 * ureg.W * ureg.m**3 * ureg.eV**1.5

        for species in self.species:
            weight = self._weight_values[species]
            integrator = self.integrators[species].__getattribute__(integrator_method)

            weighted_L_INT += weight * integrator(start_temp, stop_temp)

        return weighted_L_INT

    @staticmethod
    def build_L_int_integrator(
        species_atomic_data: xr.Dataset | SpeciesMavrinData,
        electron_density: Unitfull,
        ne_tau: Unitfull,
        rtol_nearest: float = 1e-6,
    ) -> Callable[[Unitfull, Unitfull], Unitfull]:
        r"""Build an interpolator to calculate the integral of L_{int}$ between arbitrary temperature points.

        $L_int = \\int_a^b L_z(T_e) sqrt(T_e) dT_e$ where $L_z$ is a cooling curve for an impurity species.
        This is used in the calculation of the radiated power associated with a given impurity.
        """
        if isinstance(species_atomic_data, SpeciesMavrinData):
            Lz_curve = species_atomic_data.get_Lz_curve(ne_tau)
        else:
            electron_density_ref = magnitude_in_units(electron_density, ureg.m**-3)
            ne_tau_ref = magnitude_in_units(ne_tau, ureg.m**-3 * ureg.s)

            # Select an ne_tau value, requiring that the nearest value is close to the requested value
            Lz_curve_at_ne_tau = species_atomic_data.equilibrium_Lz.sel(
                dim_ne_tau=ne_tau_ref, method="nearest", tolerance=rtol_nearest * ne_tau_ref
            )
            # Use interpolation to find the value at the given electron density
            Lz_curve = Lz_curve_at_ne_tau.pint.dequantify().interp(dim_electron_density=electron_density_ref).pint.quantify()

        electron_temp = Lz_curve.dim_electron_temp
        Lz_sqrt_Te = Lz_curve * np.sqrt(electron_temp)

        interpolator = InterpolatedUnivariateSpline(electron_temp, magnitude(Lz_sqrt_Te), ext=3)

        def L_int(start_temp: float, stop_temp: float) -> float:
            integrated_Lz: float = interpolator.integral(start_temp, stop_temp)
            return integrated_Lz

        L_int_integrator: Callable[[Unitfull, Unitfull], Unitfull] = wraps_ufunc(
            input_units=dict(start_temp=ureg.eV, stop_temp=ureg.eV), return_units=dict(L_int=ureg.W * ureg.m**3 * ureg.eV**1.5)
        )(L_int)
        return L_int_integrator

    @classmethod
    def empty(cls) -> Self:
        """Returns an empty RadiationIntegralInterpolator which always returns 0.0."""
        return cls.from_list(impurity_species_list=[], impurity_weights_list=[], atomic_data=None)

    @classmethod
    def from_list(
        cls,
        impurity_species_list: list[str | AtomicSpecies],
        impurity_weights_list: list[float],
        atomic_data: AtomicData | None,
        ne_tau: Unitfull = 0.5 * ureg.ms * ureg.n20,
        electron_density: Unitfull = 1.0 * ureg.n20,
        rtol_nearest: float = 1e-6,
    ) -> Self:
        """Returns a RadiationIntegralInterpolator from linked lists of impurity species and weights."""
        species_enums = [s if isinstance(s, AtomicSpecies) else AtomicSpecies[s] for s in impurity_species_list]
        species, weights = setup_impurities(species_enums, impurity_weights_list)
        return cls(species, weights, atomic_data, ne_tau, electron_density, rtol_nearest)


class MeanChargeInterpolator:
    """Mean charge state of each impurity species in a set, as a function of electron temperature."""

    spline_ext = 3  # clamp to the end values outside the data

    def __init__(
        self,
        impurity_species_list: xr.DataArray,
        atomic_data: AtomicData | MavrinData | None,
        ne_tau: Unitfull = 0.5 * ureg.ms * ureg.n20,
        electron_density: Unitfull = 1.0 * ureg.n20,
        rtol_nearest: float = 1e-6,
    ) -> None:
        """Initializes a MeanChargeInterpolator from a list of impurity species."""
        assert np.ndim(impurity_species_list) == 1

        self.species = values(impurity_species_list.dropna(dim="dim_species"))
        self.is_empty = len(self.species) == 0

        self.spline_coeffs = dict()  # cubic spline (knots, coefficients, degree) of Z(Te in eV), evaluated with splev
        self.interpolators = dict()
        for species in self.species:
            self.spline_coeffs[species] = self.build_mean_charge_spline_coeffs(
                item(atomic_data).datasets[_species_as_enum(species)], electron_density, ne_tau, rtol_nearest
            )
            self.interpolators[species] = self._wrap_spline_coeffs(self.spline_coeffs[species])

    def __call__(self, electron_temp: Unitfull) -> Unitfull:
        """Return the mean charge of each impurity species, handling input and output units."""
        return self._inner(electron_temp, interpolator_method="__call__")

    def unitless_eval(self, electron_temp: Unitfull) -> Unitfull:
        """Return the mean charge of each impurity species, without handling input and output units."""
        return self._inner(electron_temp, interpolator_method="unitless_func")

    def _inner(self, electron_temp: Unitfull, interpolator_method: str) -> Unitfull:
        """Common function for unitless and unit-aware eval."""
        if self.is_empty:
            return xr.DataArray([], dims="dim_species").broadcast_like(xr.DataArray(electron_temp))

        mean_charge = [
            xr.DataArray(self.interpolators[species_obj].__getattribute__(interpolator_method)(electron_temp))
            for species_obj in self.species
        ]

        return xr.concat(mean_charge, dim=xr.DataArray(self.species, dims="dim_species"))

    @classmethod
    def build_mean_charge_spline_coeffs(
        cls, species_atomic_data: xr.Dataset | SpeciesMavrinData, electron_density, ne_tau, rtol_nearest=1e-6
    ) -> tuple:
        """Fit the interpolating cubic spline of mean charge against electron temperature in eV, as splrep's (knots, coefficients, degree)."""
        electron_temp, mean_z = cls._mean_charge_curve(species_atomic_data, electron_density, ne_tau, rtol_nearest)
        return splrep(electron_temp, mean_z, k=3, s=0)

    @staticmethod
    def _mean_charge_curve(species_atomic_data: xr.Dataset | SpeciesMavrinData, electron_density, ne_tau, rtol_nearest=1e-6):
        """Return the mean charge curve as (electron temperature in eV, mean charge) arrays."""
        if isinstance(species_atomic_data, SpeciesMavrinData):
            mean_z_curve = species_atomic_data.get_mean_charge_curve(ne_tau)
        else:
            electron_density_ref = magnitude_in_units(electron_density, ureg.m**-3)
            ne_tau_ref = magnitude_in_units(ne_tau, ureg.m**-3 * ureg.s)

            # Select an ne_tau value, requiring that the nearest value is close to the requested value
            mean_z_curve_at_ne_tau = species_atomic_data.equilibrium_mean_charge_state.sel(
                dim_ne_tau=ne_tau_ref, method="nearest", tolerance=rtol_nearest * ne_tau_ref
            )
            # Use interpolation to find the value at the given electron density
            mean_z_curve = mean_z_curve_at_ne_tau.pint.dequantify().interp(dim_electron_density=electron_density_ref).pint.quantify()

        return mean_z_curve.dim_electron_temp, magnitude(mean_z_curve)

    @staticmethod
    def _wrap_spline_coeffs(spline_coeffs: tuple) -> Callable[[Unitfull], Unitfull]:
        """Wrap mean-charge spline coefficients to handle units; clamped outside the data, as in physics._z_terms."""

        def mean_charge_state(electron_temp: float) -> float:
            interpolated_mean_z: float = splev(electron_temp, spline_coeffs, ext=MeanChargeInterpolator.spline_ext)
            return interpolated_mean_z

        mean_charge_state_integrator = wraps_ufunc(
            input_units=dict(electron_temp=ureg.eV), return_units=dict(mean_charge_state=ureg.dimensionless)
        )(mean_charge_state)
        return mean_charge_state_integrator

    @classmethod
    def empty(cls) -> Self:
        """Returns an empty MeanChargeInterpolator which always returns 0.0."""
        return cls.from_list(impurity_species_list=[], atomic_data=None)

    @classmethod
    def from_list(
        cls,
        impurity_species_list: list[str | AtomicSpecies],
        atomic_data: AtomicData | MavrinData | None,
        ne_tau: Unitfull = 0.5 * ureg.ms * ureg.n20,
        electron_density: Unitfull = 1.0 * ureg.n20,
        rtol_nearest: float = 1e-6,
    ) -> Self:
        """Returns a MeanChargeInterpolator from a list of impurity species."""
        species_enums = np.array([s if isinstance(s, AtomicSpecies) else AtomicSpecies[s] for s in impurity_species_list])
        species = xr.DataArray(species_enums, coords={"dim_species": species_enums})
        return cls(species, atomic_data, ne_tau, electron_density, rtol_nearest)


@declare_algorithm(return_keys=["seed_impurity_radiation_integral"])
def build_seed_impurity_radiation_integral(
    seed_impurity_species,
    seed_impurity_weights,
    atomic_data,
    reference_ne_tau=0.5 * ureg.ms * ureg.n20,
    reference_electron_density=1.0 * ureg.n20,
    rtol_nearest_for_atomic_data=1e-6,
) -> RadiationIntegralInterpolator:
    """Build a RadiationIntegralInterpolator for the seed impurities."""
    return RadiationIntegralInterpolator(
        seed_impurity_species,
        seed_impurity_weights,
        atomic_data,
        reference_ne_tau,
        reference_electron_density,
        rtol_nearest_for_atomic_data,
    )


@declare_algorithm(return_keys=["fixed_impurity_radiation_integral"])
def build_fixed_impurity_radiation_integral(
    fixed_impurity_species,
    fixed_impurity_weights,
    atomic_data,
    reference_ne_tau=0.5 * ureg.ms * ureg.n20,
    reference_electron_density=1.0 * ureg.n20,
    rtol_nearest_for_atomic_data=1e-6,
) -> RadiationIntegralInterpolator:
    """Build a RadiationIntegralInterpolator for the fixed impurities."""
    return RadiationIntegralInterpolator(
        fixed_impurity_species,
        fixed_impurity_weights,
        atomic_data,
        reference_ne_tau,
        reference_electron_density,
        rtol_nearest_for_atomic_data,
    )


@declare_algorithm(return_keys=["seed_impurity_mean_charge"])
def build_seed_impurity_mean_charge(
    seed_impurity_species,
    atomic_data,
    reference_ne_tau=0.5 * ureg.ms * ureg.n20,
    reference_electron_density=1.0 * ureg.n20,
    rtol_nearest_for_atomic_data=1e-6,
) -> MeanChargeInterpolator:
    """Build a MeanChargeInterpolator for the seed impurities."""
    return MeanChargeInterpolator(
        seed_impurity_species, atomic_data, reference_ne_tau, reference_electron_density, rtol_nearest_for_atomic_data
    )


@declare_algorithm(return_keys=["fixed_impurity_mean_charge"])
def build_fixed_impurity_mean_charge(
    fixed_impurity_species,
    atomic_data,
    reference_ne_tau=0.5 * ureg.ms * ureg.n20,
    reference_electron_density=1.0 * ureg.n20,
    rtol_nearest_for_atomic_data=1e-6,
) -> MeanChargeInterpolator:
    """Build a MeanChargeInterpolator for the fixed impurities."""
    return MeanChargeInterpolator(
        fixed_impurity_species, atomic_data, reference_ne_tau, reference_electron_density, rtol_nearest_for_atomic_data
    )
