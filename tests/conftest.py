"""Session fixtures."""

import pytest
from cfspopcon.unit_handling import ureg
from regression_common import build_atomic_interpolators, build_base_kwargs

import cfspopcon
from extended_lengyel.iterative_solver import models, solver


@pytest.fixture(scope="session", autouse=True)
def registered_plugin_algorithms():
    """Register the package once, and record the algorithm names that registration adds."""
    return cfspopcon.register_plugin("extended_lengyel")


@pytest.fixture(scope="module")
def base_kwargs() -> dict:
    """Shared plasma parameters and impurity interpolators for a direct call of a model."""
    return {**build_base_kwargs(), **build_atomic_interpolators()}


@pytest.fixture(scope="module")
def base_inputs(base_kwargs) -> solver.ModelInputs:
    """ModelInputs built the same way as the public forward wrapper, so tests can change one field."""
    captured = {}
    original = models.run_extended_lengyel_solver

    def grab(p, mode, fixed_neutral_pressure):
        captured["p"] = p
        return original(p, mode, fixed_neutral_pressure)

    models.run_extended_lengyel_solver = grab
    try:
        models.run_forward_extended_lengyel_model(
            seed_impurity_concentration=0.038 * ureg.dimensionless,
            separatrix_electron_density=3.3 * ureg.n19,
            **base_kwargs,
        )
    finally:
        models.run_extended_lengyel_solver = original
    return captured["p"]
