"""The Kallenbach translation matches the paper's figure, and the spatial Lengyel model matches that translation."""

import cfspopcon
import numpy as np
import pytest
import xarray as xr
from cfspopcon.unit_handling import ureg
from cfspopcon.unit_handling import magnitude as mag
from regression_common import TIGHT_ODE
from scipy.interpolate import interp1d

import extended_lengyel
from extended_lengyel.kallenbach_model.reference_data import read_kallenbach_figure_4_reference
from extended_lengyel.xr_helpers import promote_to_coordinate


def _kallenbach_dataset():
    """Run the IDL translation on the notebook case."""
    algorithm = cfspopcon.registry["kallenbach_idl_translation"]
    dataset = xr.Dataset(
        data_vars=extended_lengyel.read_config(
            filepath=extended_lengyel.directories.notebook_dir / "config.yml",
            elements=["base", "machine_geometry", "target_constraints", "fast_neutrals", "field_at_omp"],
            keys=algorithm.input_keys,
            allowed_missing=algorithm.default_keys,
            warn_if_unused=False,  # the shared notebook config holds keys for other algorithms
        )
    )
    algorithm.validate_inputs(dataset)
    dataset = algorithm.update_dataset(dataset)
    dataset["dim_s_parallel"] = dataset["s_parallel"].pint.to(ureg.m).pint.magnitude
    return dataset


def _within_figure_tolerance(reference, values, rtol=0.25) -> None:
    """Interpolate the model onto the digitized figure points and require the relative error under rtol."""
    interpolator = interp1d(mag(values["dim_s_parallel"]), mag(values), bounds_error=False)
    difference = np.nanmax(np.abs((interpolator(reference["x"]) - reference["y"]) / reference["y"]))
    assert difference < rtol


@pytest.fixture(scope="module")
def dataset():
    """The Kallenbach figure-4 case, run once for every panel of the figure."""
    return _kallenbach_dataset()


@pytest.fixture(scope="module")
def reference_data():
    """Digitized points from Kallenbach figure 4."""
    return read_kallenbach_figure_4_reference()


@pytest.mark.parametrize(
    ("panel", "variable", "unit"),
    [
        ("charge_exchange_power_loss_left", "charge_exchange_power_loss_density", ureg.MW / ureg.m**3),
        ("ionization_power_loss_left", "ionization_power_loss_density", ureg.MW / ureg.m**3),
        ("nitrogen_radiation_left", "impurity_radiated_power_density", ureg.MW / ureg.m**3),
        ("nitrogen_radiation_right", "impurity_radiated_power_density", ureg.MW / ureg.m**3),
        ("static_pressure_left", "static_pressure", ureg.Pa),
        ("electron_temp_left", "electron_temp", ureg.eV),
        ("electron_temp_right", "electron_temp", ureg.eV),
        ("electron_density_left", "electron_density", ureg.n20),
        ("electron_density_right", "electron_density", ureg.n20),
        ("neutral_density_left", "neutral_density", ureg.n20),
    ],
)
def test_kallenbach_matches_figure_4(dataset, reference_data, panel, variable, unit):
    """Each panel of figure 4 is within 25% of the digitized curve, the tolerance of that comparison."""
    _within_figure_tolerance(reference_data[panel], dataset[variable].pint.to(unit))


def test_hydrogen_radiated_power_is_continuous_at_the_target(dataset):
    """The target point uses the same ion-density form as the interior points, so the first step does not jump."""
    radiated_power = dataset["hydrogen_radiated_power_density"].pint.magnitude
    assert radiated_power[0] == pytest.approx(radiated_power[1], rel=1e-3)


def test_total_pressure_matches_figure_4(dataset, reference_data):
    """Total pressure is static plus dynamic, compared with both panels of the figure."""
    total = (dataset["static_pressure"] + dataset["dynamic_pressure"]).pint.to(ureg.Pa)
    _within_figure_tolerance(reference_data["total_pressure_left"], total)
    _within_figure_tolerance(reference_data["total_pressure_right"], total)


def test_mach_number_matches_figure_4(dataset, reference_data):
    """The figure shows the Mach number as a positive speed; the model is compared on the absolute value."""
    _within_figure_tolerance(reference_data["mach_number_left"], np.abs(dataset["mach_number"]))


def _spatial_case(run_lengyel_model: bool, use_cc_fit: bool, **overrides):
    """Build either the spatial Lengyel run or the Kallenbach run it is compared with."""
    if use_cc_fit:
        names = (
            [
                "initialize_kallenbach_model",
                "calc_electron_temp_at_cc_interface_from_kallenbach_fit",
                "calc_electron_density_at_cc_interface_from_kallenbach_fit",
                "calc_SOL_power_loss_fraction_in_cc_from_kallenbach_fit",
                "calc_q_parallel_at_cc_interface",
                "ignore_s_parallel_width_for_cc_interface",
                "run_spatial_lengyel_model",
                "postprocess_spatial_lengyel_model",
            ]
            if run_lengyel_model
            else ["initialize_kallenbach_model", "run_kallenbach_model", "postprocess_kallenbach_model"]
        )
        algorithm = cfspopcon.CompositeAlgorithm.from_list(names)
    elif run_lengyel_model:
        algorithm = cfspopcon.CompositeAlgorithm.from_list(
            ["kallenbach_model_to_cc", "run_spatial_lengyel_model", "postprocess_spatial_lengyel_model"]
        )
    else:
        algorithm = cfspopcon.registry["kallenbach_model"]
    return _run_notebook_case(algorithm, **overrides)


def _run_notebook_case(algorithm, **overrides):
    """Run an algorithm on the notebook case with the given input overrides."""
    values = extended_lengyel.read_config(
        filepath=extended_lengyel.directories.notebook_dir / "config.yml",
        elements=["base", "machine_geometry", "target_constraints", "field_at_omp"],
        keys=algorithm.input_keys,
        allowed_missing=algorithm.default_keys,
        warn_if_unused=False,  # the shared notebook config holds keys for other algorithms
    )
    values.update(overrides)
    dataset = xr.Dataset(data_vars=values)
    algorithm.validate_inputs(dataset)
    return algorithm.update_dataset(dataset)


@pytest.mark.parametrize("use_cc_fit", [False, True], ids=["interface_from_kallenbach", "interface_from_cc_fit"])
def test_spatial_lengyel_matches_kallenbach(use_cc_fit):
    """Scan heat flux, target temperature and concentration; the spatial model stays within 1% (5% for the cc fit) of Kallenbach."""
    scan = dict(
        heat_flux_perp_to_target=promote_to_coordinate(np.logspace(-1, 1, num=10), ureg.MW / ureg.m**2, "heat_flux_perp_to_target"),
        target_electron_temp=promote_to_coordinate(np.logspace(np.log10(2.0), np.log10(50), num=10), ureg.eV, "target_electron_temp"),
        seed_impurity_concentration=promote_to_coordinate([1.0, 2.0, 4.0], ureg.percent, "seed_impurity_concentration"),
    )
    lengyel = _spatial_case(True, use_cc_fit, **scan)
    reference = _spatial_case(False, use_cc_fit, **scan)
    tolerance = 5e-2 if use_cc_fit else 1e-2
    for key in ("separatrix_electron_density", "separatrix_electron_temp", "q_parallel"):
        if use_cc_fit:
            assert np.abs(1.0 - lengyel[key] / reference[key]).mean() < tolerance
        else:
            xr.testing.assert_allclose(lengyel[key], reference[key], rtol=tolerance)


def test_spatial_lengyel_without_radiation_is_the_conduction_solution():
    """With no radiation and a uniform field, T^3.5 grows linearly in s with the flux, n T is constant, and b_q multiplies q at the X-point."""
    from extended_lengyel.spatial_lengyel_model import integrate_spatial_lengyel

    n0, t0, q0, kappa, broadening = 3.0e20, 6.0, 5.0e7, 2.0e3, 2.0
    result = integrate_spatial_lengyel(
        electron_density_at_cc_interface=n0,
        electron_temp_at_cc_interface=t0,
        q_parallel_at_cc_interface=q0,
        radiated_power_coefficient=lambda _n, _t: 0.0,
        divertor_heat_conductivity_factor=kappa,
        upstream_heat_conductivity_factor=kappa,
        heat_flux_broadening_factor=broadening,
        s_parallel_at_cc_interface=0.0,
        divertor_parallel_length=5.0,
        parallel_connection_length=20.0,
        **TIGHT_ODE,
    )
    t_xpoint = (t0**3.5 + 3.5 * q0 * 5.0 / kappa) ** (1 / 3.5)
    t_upstream = (t_xpoint**3.5 + 3.5 * broadening * q0 * 15.0 / kappa) ** (1 / 3.5)
    assert result.converged
    assert result.divertor_entrance_electron_temp == pytest.approx(t_xpoint, rel=1e-6)
    assert result.separatrix_electron_temp == pytest.approx(t_upstream, rel=1e-6)
    assert result.divertor_entrance_electron_density * result.divertor_entrance_electron_temp == pytest.approx(n0 * t0, rel=1e-6)
    assert result.separatrix_electron_density * result.separatrix_electron_temp == pytest.approx(n0 * t0, rel=1e-6)
    assert result.divertor_entrance_q_parallel == pytest.approx(q0, rel=1e-6)
    assert result.q_parallel == pytest.approx(broadening * q0, rel=1e-6)


def test_kallenbach_to_cc_fails_when_conduction_never_dominates():
    """An unreachable conducted fraction has no interface, so the run reports failure instead of the divertor-entrance state."""
    algorithm = cfspopcon.registry["kallenbach_model_to_cc"]
    reached = _run_notebook_case(algorithm)
    assert reached["model_success"].item()
    unreachable = _run_notebook_case(algorithm, conducted_fraction_at_cc_interface=2.0)
    assert not unreachable["model_success"].item()
    assert np.isnan(unreachable["s_parallel_at_cc_interface"].item())
