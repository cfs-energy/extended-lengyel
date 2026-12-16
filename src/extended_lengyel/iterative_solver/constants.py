"""Physical constants, unit-conversion factors and fit coefficients shared by the extended Lengyel models."""

from importlib.resources import files
from typing import Any

import numpy as np
import yaml
from cfspopcon.unit_handling import dimensionless_magnitude, magnitude_in_units, ureg


def _number(quantity, units) -> float:
    """Numeric value of a pint quantity in the given units.

    ``dimensionless_magnitude`` accepts only a dimensionless quantity, so the value is the
    ratio of the converted quantity to one of those units.
    """
    one = ureg.Quantity(1.0, units)
    return float(dimensionless_magnitude(quantity.to(units) / one))


mu_0 = _number(1.0 * ureg.mu_0, ureg.m * ureg.T / ureg.A)  # meter * tesla / ampere
amu_to_kg = _number(1.0 * ureg.amu, ureg.kg)  # kilogram / amu
elementary_charge = _number(1.0 * ureg.elementary_charge, ureg.C)  # coulomb
boltzmann_constant = _number(1.0 * ureg.boltzmann_constant, ureg.J / ureg.K)  # joule/kelvin
MA_to_A = float(magnitude_in_units(1.0 * ureg.MA, ureg.A))
MW_to_W = float(magnitude_in_units(1.0 * ureg.MW, ureg.W))
eV_to_J = float(magnitude_in_units(1.0 * ureg.eV, ureg.J))
n20_to_m3 = float(magnitude_in_units(1.0 * ureg.n20, ureg.m**-3))

kappa_e0 = 2390.0  # W / (m * eV**3.5)

# Share of the power into the divertor carried within the first lambda_q of an exponential heat-flux profile
FRACTION_OF_POWER_IN_FIRST_LAMBDA_Q = 1.0 - 1.0 / np.e

# Tolerances for the iterative solvers' convergence test (np.allclose kwargs)
CONVERGENCE: dict[str, Any] = dict(equal_nan=False, atol=0.0, rtol=1e-6)

# Coefficients for the convection-layer loss functions, read from the single source curve_fit.yml
# (equation 33 from Stangeby, 2018, PPCF 60 044022; see physics.temperature_fit_function).
# importlib.resources reads the file out of the installed package, including a wheel.
_fits = yaml.safe_load(files("extended_lengyel").joinpath("curve_fit.yml").read_text())
_FIT_KEYS = ("amplitude", "width", "shape")
MOMENTUM_LOSS_FIT = {key: _fits["fmom_coeffs"][key] for key in _FIT_KEYS}
POWER_LOSS_FIT = {key: _fits["fpow_coeffs"][key] for key in _FIT_KEYS}
DENSITY_LOSS_FIT = {key: _fits["fdens_coeffs"][key] for key in _FIT_KEYS}
