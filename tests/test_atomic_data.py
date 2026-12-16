"""The impurity interpolators agree between radas and Mavrin, and Z_eff equals Z_i from an independent scipy spline of the same curve."""

import numpy as np
import pytest
from scipy.interpolate import InterpolatedUnivariateSpline, splev
from cfspopcon.formulas.atomic_data.atomic_data import read_atomic_data
from cfspopcon.named_options import AtomicSpecies
from cfspopcon.unit_handling import magnitude_in_units, ureg

from extended_lengyel.atomic_data.adas import AtomicSpeciesAdasData
from extended_lengyel.atomic_data.interpolators import (
    MeanChargeInterpolator,
    RadiationIntegralInterpolator,
    build_seed_impurity_radiation_integral,
)
from extended_lengyel.config import setup_impurities
from extended_lengyel.directories import radas_dir
from extended_lengyel.atomic_data.mavrin import read_mavrin_data
from extended_lengyel.iterative_solver import physics


def test_nitrogen_radiation_integral_agrees_between_radas_and_mavrin():
    """Integrate nitrogen from 10 to 20 eV on both datasets; they are different fits, so the tolerance is 10%."""
    species, weights = setup_impurities([AtomicSpecies.Nitrogen], [1.0])
    radas_data, _ = read_atomic_data(radas_dir=radas_dir)
    radas_integral = build_seed_impurity_radiation_integral(species, weights, radas_data)
    mavrin_integral = build_seed_impurity_radiation_integral(species, weights, read_mavrin_data())
    unit = ureg.eV**1.5 * ureg.m**3 * ureg.W

    assert np.isclose(
        magnitude_in_units(radas_integral(10.0 * ureg.eV, 20.0 * ureg.eV), unit),
        magnitude_in_units(mavrin_integral(10.0 * ureg.eV, 20.0 * ureg.eV), unit),
        rtol=1e-1,
    )


@pytest.mark.parametrize("temperature", [15.0, np.geomspace(0.5, 2000.0, 50)], ids=["scalar", "array"])
def test_z_effective_equals_the_interpolator_splines(base_inputs, temperature):
    """Z_eff is exactly 1 + sum_i c_i w_i Z_i (Z_i - 1), with Z_i from InterpolatedUnivariateSpline(ext=3) built on the same mean-charge curve."""
    concentration, enrichment, p = 0.03, 2.5, base_inputs
    mavrin = read_mavrin_data()
    ne_tau, density = 0.5 * ureg.ms * ureg.n20, 1.0 * ureg.n20
    expected = np.full(np.shape(temperature), 1.0)
    for mean_charge, integral, c in (
        (p.seed_impurity_mean_charge, p.seed_impurity_radiation_integral, concentration),
        (p.fixed_impurity_mean_charge, p.fixed_impurity_radiation_integral, 1.0),
    ):
        for species, weight in zip(mean_charge.species, integral.weights.values, strict=True):
            Te, Z = MeanChargeInterpolator._mean_charge_curve(mavrin.datasets[species], density, ne_tau)
            mean_z = InterpolatedUnivariateSpline(Te, Z, ext=3)(temperature)
            expected += mean_z * (mean_z - 1.0) * (c * weight / enrichment)

    actual = physics.calc_z_effective_at_temperature(concentration, temperature, p, enrichment_factor=enrichment)
    assert np.shape(actual) == np.shape(temperature)
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("species", ["deuterium", "nitrogen"])
def test_adas_rates_reproduce_the_grid_and_clamp_outside_it(species):
    """Log-space interpolation returns the stored value at grid nodes (axis order, units) and the edge value beyond the grid."""
    data = AtomicSpeciesAdasData(species)
    curves = (data.ionization_rate, data.recombination_rate, data.charge_exchange_rate, data.radiative_power_coeff, data.mean_charge)
    for curve in curves:
        array = curve.dataarray
        density, temp = array.dim_electron_density.values, array.dim_electron_temp.values
        for i, j in [(0, 0), (len(density) // 2, len(temp) // 3), (-1, -1), (3, -2)]:
            stored = float(array.isel(dim_electron_density=i, dim_electron_temp=j))
            assert curve.unitless_eval(density[i], temp[j]) == pytest.approx(stored, rel=1e-9)
        corner = float(array.isel(dim_electron_density=-1, dim_electron_temp=-1))
        assert curve.unitless_eval(density[-1] * 100.0, temp[-1] * 100.0) == pytest.approx(corner, rel=1e-9)
        assert np.isnan(curve.unitless_eval(0.0, temp[0]))


def test_radiation_integral_is_additive_and_zero_outside_the_data():
    """L_INT over [a, c] is the sum over [a, b] and [b, c]; it is zero outside the tabulated range and for a reversed interval."""
    integral = RadiationIntegralInterpolator.from_list([AtomicSpecies.Nitrogen], [1.0], read_mavrin_data())
    assert integral.unitless_eval(2.0, 30.0) == pytest.approx(
        integral.unitless_eval(2.0, 9.0) + integral.unitless_eval(9.0, 30.0), rel=1e-12
    )
    assert integral.unitless_eval(2.0, 30.0) > 0.0
    assert integral.unitless_eval(1.0e-3, 0.5) == 0.0
    assert integral.unitless_eval(1.0e6, 2.0e6) == 0.0
    assert integral.unitless_eval(30.0, 2.0) == 0.0


def test_mean_charge_interpolator_matches_its_splines_and_clamps():
    """The unit-aware call equals the stored spline, and is flat beyond the tabulated temperatures."""
    mean_charge = MeanChargeInterpolator.from_list([AtomicSpecies.Nitrogen], read_mavrin_data())
    temps = np.array([0.1, 5.0, 100.0, 1.0e7])
    values = np.squeeze(magnitude_in_units(mean_charge(temps * ureg.eV), ureg.dimensionless))
    coeffs = mean_charge.spline_coeffs[AtomicSpecies.Nitrogen]
    assert np.array_equal(values, splev(temps, coeffs, ext=3))
    assert values[0] == splev(1.0e-3, coeffs, ext=3)
    assert values[3] == splev(1.0e9, coeffs, ext=3)
    assert 0.0 < values[1] < values[2] <= values[3] <= 7.0
