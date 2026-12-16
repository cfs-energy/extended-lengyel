"""Root classification and the multiple-roots and no-seeding boundaries of the seeded bifurcation diagram, on input.yml."""

from pathlib import Path

import numpy as np
import pytest

from extended_lengyel.cli import build_case_dataset
from extended_lengyel.steady_states import (
    find_multiple_roots_boundary,
    find_steady_state_roots,
    find_no_seeding_boundary,
    bracket_inverse_seed_fraction,
    model_inputs_from_dataset,
)

DENSITY_RANGE = (1.0e19, 2.0e20)


@pytest.fixture(scope="module")
def case():
    p = model_inputs_from_dataset(build_case_dataset(Path(__file__).parents[1] / "input.yml"))
    return p, p.target_electron_temp


def test_unseeded_cold_root_sits_at_the_target_temperature_at_the_no_seeding_density(case):
    p, target = case
    n_zero = find_no_seeding_boundary(p, target, DENSITY_RANGE)

    assert find_steady_state_roots(p, n_zero, 0.0).cold == pytest.approx(target, rel=1e-3)
    assert np.isfinite(bracket_inverse_seed_fraction(p, 0.95 * n_zero, target))
    assert np.isnan(bracket_inverse_seed_fraction(p, 1.05 * n_zero, target))  # a negative fraction is reported as no solution


def test_hot_and_unstable_roots_exist_only_below_the_multiple_roots_boundary(case):
    p, target = case
    boundary = find_multiple_roots_boundary(p, target, DENSITY_RANGE, rtol=1e-3)
    below_density, above_density = 0.98 * boundary.separatrix_electron_density, 1.02 * boundary.separatrix_electron_density

    below = find_steady_state_roots(p, below_density, bracket_inverse_seed_fraction(p, below_density, target))
    above = find_steady_state_roots(p, above_density, bracket_inverse_seed_fraction(p, above_density, target))
    assert below.cold == pytest.approx(target, rel=1e-3)
    assert below.unstable < boundary.target_electron_temp < below.hot
    assert above.cold == pytest.approx(target, rel=1e-3)
    assert np.isnan(above.hot) and np.isnan(above.unstable)


def test_boundaries_are_none_outside_the_density_range(case):
    p, target = case

    assert find_no_seeding_boundary(p, target, (1.0e19, 2.0e19)) is None
    assert find_multiple_roots_boundary(p, target, (3.0e19, 6.0e19)) is None
