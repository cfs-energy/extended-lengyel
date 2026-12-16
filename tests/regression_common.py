"""Shared setup for the stored regression results and the script that regenerates them."""

import json
from pathlib import Path

import cfspopcon
import numpy as np
import xarray as xr
from cfspopcon.named_options import AtomicSpecies
from cfspopcon.unit_handling import magnitude_in_units, ureg

from extended_lengyel.atomic_data.interpolators import RadiationIntegralInterpolator, MeanChargeInterpolator
from extended_lengyel.iterative_solver import (
    run_forward_extended_lengyel_model,
    run_forward_extended_lengyel_model_with_fixed_neutral_pressure,
    run_inverse_extended_lengyel_model,
    run_inverse_extended_lengyel_model_with_fixed_neutral_pressure,
)
from extended_lengyel.atomic_data.mavrin import read_mavrin_data

# Tight ODE settings: the reference solution when a test calls integrate_spatial_lengyel directly.
TIGHT_ODE = dict(ode_method="LSODA", ode_rtol=1e-9, ode_atol=1e-12)
REGRESSION_DIR = Path(__file__).parent / "regression_results"
# One file per group. The extended Lengyel file keeps the four iterative models.
REGRESSION_GROUPS = {
    "extended_lengyel": ("forward", "forward_pdiv", "inverse", "inverse_pdiv"),
    "kallenbach": ("kallenbach",),
    "spatial_lengyel": ("spatial_lengyel",),
}
MODELS = {
    "forward": run_forward_extended_lengyel_model,
    "forward_pdiv": run_forward_extended_lengyel_model_with_fixed_neutral_pressure,
    "inverse": run_inverse_extended_lengyel_model,
    "inverse_pdiv": run_inverse_extended_lengyel_model_with_fixed_neutral_pressure,
}

# Composite algorithms. The stored cases keep their scalar outputs; the parallel profiles are not pinned.
FIELD_LINE_MODELS = {
    "kallenbach": "kallenbach_model",
    "spatial_lengyel": "spatial_lengyel_model",
}


def regression_path(group: str) -> Path:
    """Path of the regression file for one group of models."""
    return REGRESSION_DIR / f"{group}.json"


def load_regression(path: Path) -> dict:
    """Read a stored regression-results file."""
    return json.loads(path.read_text())


def load_stored_results() -> dict:
    """Load every regression file into one collection of models and skipped cases."""
    models = {}
    skipped_cases = []
    for group in REGRESSION_GROUPS:
        document = load_regression(regression_path(group))
        models.update(document["models"])
        skipped_cases.extend(document["metadata"]["skipped_cases"])
    return dict(models=models, metadata=dict(skipped_cases=skipped_cases))


# Units used to (de)serialize the per-case input overrides in the regression file.
OVERRIDE_UNITS = {
    "target_electron_temp": ureg.eV,
    "seed_impurity_concentration": ureg.dimensionless,
    "separatrix_electron_density": ureg.n19,
    "target_neutral_pressure": ureg.Pa,
    "power_crossing_separatrix": ureg.MW,
    "heat_flux_perp_to_target": ureg.MW / ureg.m**2,
}

# Units used to (de)serialize the model outputs in the regression file.
# converged is stored as a plain bool (unit None).
OUTPUT_UNITS = {
    "target_electron_temp": ureg.eV,
    "seed_impurity_concentration": ureg.dimensionless,
    "separatrix_electron_density": ureg.m**-3,
    "target_electron_flux": ureg.m**-2 * ureg.s**-1,
    "target_neutral_pressure": ureg.Pa,
    "alpha_t": ureg.dimensionless,
    "q_parallel": ureg.W / ureg.m**2,
    "heat_flux_perp_to_target": ureg.W / ureg.m**2,
    "separatrix_z_effective": ureg.dimensionless,
    "separatrix_electron_temp": ureg.eV,
    "converged": None,
    "divertor_entrance_electron_temp": ureg.eV,
    "divertor_entrance_electron_density": ureg.m**-3,
    "divertor_entrance_q_parallel": ureg.W / ureg.m**2,
    "separatrix_total_pressure": ureg.Pa,
    "SOL_momentum_loss_fraction": ureg.dimensionless,
    "SOL_power_loss_fraction": ureg.dimensionless,
    "s_parallel_at_cc_interface": ureg.m,
    "electron_density_at_cc_interface": ureg.m**-3,
    "electron_temp_at_cc_interface": ureg.eV,
    "q_parallel_at_cc_interface": ureg.W / ureg.m**2,
    "SOL_power_loss_fraction_in_cc": ureg.dimensionless,
    "SOL_momentum_loss_fraction_in_cc": ureg.dimensionless,
    "electron_temp_ratio_in_cc": ureg.dimensionless,
    "electron_density_ratio_in_cc": ureg.dimensionless,
    "model_success": None,
}

# Keys stored for each model. The iterative models list their return tuple, in
# order, dropping the status and iteration count. The field-line models list
# the scalar outputs that are pinned; their parallel profiles are not.
MODEL_RETURN_KEYS = {
    "forward": (
        "target_electron_temp",
        "target_electron_flux",
        "target_neutral_pressure",
        "alpha_t",
        "q_parallel",
        "heat_flux_perp_to_target",
        "separatrix_z_effective",
        "separatrix_electron_temp",
        "converged",
    ),
    "forward_pdiv": (
        "target_electron_temp",
        "separatrix_electron_density",
        "target_electron_flux",
        "alpha_t",
        "q_parallel",
        "heat_flux_perp_to_target",
        "separatrix_z_effective",
        "separatrix_electron_temp",
        "converged",
    ),
    "inverse": (
        "seed_impurity_concentration",
        "target_electron_flux",
        "target_neutral_pressure",
        "alpha_t",
        "q_parallel",
        "heat_flux_perp_to_target",
        "separatrix_z_effective",
        "separatrix_electron_temp",
        "converged",
    ),
    "inverse_pdiv": (
        "seed_impurity_concentration",
        "separatrix_electron_density",
        "target_electron_flux",
        "alpha_t",
        "q_parallel",
        "heat_flux_perp_to_target",
        "separatrix_z_effective",
        "separatrix_electron_temp",
        "converged",
    ),
    "kallenbach": (
        "divertor_entrance_electron_temp",
        "divertor_entrance_q_parallel",
        "separatrix_electron_density",
        "separatrix_electron_temp",
        "separatrix_total_pressure",
        "q_parallel",
        "SOL_momentum_loss_fraction",
        "SOL_power_loss_fraction",
        "s_parallel_at_cc_interface",
        "electron_density_at_cc_interface",
        "electron_temp_at_cc_interface",
        "q_parallel_at_cc_interface",
        "SOL_power_loss_fraction_in_cc",
        "SOL_momentum_loss_fraction_in_cc",
        "electron_temp_ratio_in_cc",
        "electron_density_ratio_in_cc",
        "model_success",
    ),
    "spatial_lengyel": (
        "divertor_entrance_q_parallel",
        "divertor_entrance_electron_density",
        "divertor_entrance_electron_temp",
        "q_parallel",
        "separatrix_electron_density",
        "separatrix_electron_temp",
        "SOL_momentum_loss_fraction",
        "SOL_power_loss_fraction",
    ),
}


# Relative tolerance of the regression comparison; the current models reproduce the stored values to ~1e-15.
REGRESSION_RTOL = 1e-5


def _plain(key: str, value) -> bool | float:
    """A model output as a bool (unit None) or a float magnitude in the stored unit."""
    unit = OUTPUT_UNITS[key]
    return bool(value) if unit is None else float(magnitude_in_units(value, unit))


def model_outputs(model_name: str, results: tuple) -> dict:
    """Map an iterative model's return tuple to plain outputs keyed by name, dropping the status and iteration count."""
    pinned = (*results[:-3], results[-1])
    return {key: _plain(key, value) for key, value in zip(MODEL_RETURN_KEYS[model_name], pinned, strict=True)}


def compare_case(actual: dict, expected: dict) -> list[str]:
    """Compare one case's outputs against the pinned ones, returning one message per mismatch.

    The key sets must be equal, so a dropped or added output fails rather than going unchecked. Booleans
    (``converged``, ``model_success``) must match exactly; other outputs within REGRESSION_RTOL (NaN never matches).
    """
    mismatches = [f"{key}: only in stored outputs" for key in sorted(expected.keys() - actual.keys())]
    mismatches += [f"{key}: only in actual outputs" for key in sorted(actual.keys() - expected.keys())]
    for key in expected.keys() & actual.keys():
        if isinstance(expected[key], bool):
            ok = actual[key] == expected[key]
        else:
            ok = np.isclose(actual[key], expected[key], rtol=REGRESSION_RTOL, atol=0.0)
        if not ok:
            mismatches.append(f"{key}: expected {expected[key]}, got {actual[key]}")
    return mismatches


def apply_overrides(base_kwargs: dict, overrides: dict) -> dict:
    """Return base_kwargs updated with per-case overrides (magnitudes -> pint quantities)."""
    kwargs = dict(base_kwargs)
    for key, magnitude in overrides.items():
        kwargs[key] = magnitude * OVERRIDE_UNITS[key]
    return kwargs


def build_atomic_interpolators() -> dict:
    """Build the seed/fixed impurity interpolator kwargs used by the stored cases.

    Nitrogen and argon seed impurities (weights 1.0, 0.05) and a helium fixed
    impurity (weight 1e-2), from the Mavrin data the file was generated with.
    """
    atomic_data = read_mavrin_data()
    seed, fixed = [AtomicSpecies.Nitrogen, AtomicSpecies.Argon], [AtomicSpecies.Helium]
    return dict(
        seed_impurity_radiation_integral=RadiationIntegralInterpolator.from_list(seed, [1.0, 0.05], atomic_data),
        seed_impurity_mean_charge=MeanChargeInterpolator.from_list(seed, atomic_data),
        fixed_impurity_radiation_integral=RadiationIntegralInterpolator.from_list(fixed, [1.0e-2], atomic_data),
        fixed_impurity_mean_charge=MeanChargeInterpolator.from_list(fixed, atomic_data),
    )


def build_base_kwargs() -> dict:
    """Base plasma parameters shared by the stored cases.

    The per-case file supplies the driving inputs (seed concentration or target
    temperature, and separatrix density or neutral pressure).
    """
    return dict(
        power_crossing_separatrix=5.5 * ureg.MW,
        heat_flux_broadening_factor=3.0,
        magnetic_field_on_axis=2.5 * ureg.T,
        plasma_current=1.0 * ureg.MA,
        parallel_connection_length=20.0 * ureg.m,
        divertor_parallel_length=5.0 * ureg.m,
        major_radius=1.65 * ureg.m,
        minor_radius=0.5 * ureg.m,
        elongation_psi95=1.6,
        triangularity_psi95=0.3,
        target_angle_of_incidence=3.0,
        fraction_of_P_SOL_to_divertor=2.0 / 3.0,
        sheath_heat_transmission_factor=8.0,
        maximum_iterations=100,
    )


def build_field_line_base_kwargs() -> dict:
    """Shared inputs for the Kallenbach and spatial Lengyel cases.

    The notebook nitrogen case, with the same connection lengths as ``build_base_kwargs``.
    Each stored case replaces the target temperature, seed concentration and target heat flux.
    """
    return dict(
        reference_ne_tau=0.5 * ureg.ms * ureg.n20,
        impurity_species=AtomicSpecies.Nitrogen,
        target_angle_of_incidence=3.0 * ureg.degree,
        average_ion_mass=2.0 * ureg.amu,
        sheath_heat_transmission_factor=8.0,
        hydrogen_effective_ionization_energy=15.0 * ureg.eV,
        heat_flux_broadening_factor=3.0,
        divertor_parallel_length=5.0 * ureg.m,
        parallel_connection_length=20.0 * ureg.m,
        target_electron_temp=2.34 * ureg.eV,
        seed_impurity_concentration=0.04 * ureg.dimensionless,
        heat_flux_perp_to_target=2.3 * ureg.MW / ureg.m**2,
    )


def run_field_line_model(model_name: str, overrides: dict) -> dict:
    """Run one Kallenbach or spatial Lengyel case and return its scalar outputs."""
    cfspopcon.register_plugin("extended_lengyel")
    algorithm = cfspopcon.registry[FIELD_LINE_MODELS[model_name]]
    values = apply_overrides(build_field_line_base_kwargs(), overrides)
    dataset = xr.Dataset(data_vars={key: values[key] for key in algorithm.input_keys if key in values})
    algorithm.validate_inputs(dataset)
    dataset = algorithm.update_dataset(dataset)
    return {key: _plain(key, dataset[key]) for key in MODEL_RETURN_KEYS[model_name]}


def evaluate_case(model_name: str, overrides: dict, iterative_base: dict) -> dict:
    """Run one stored case and return its outputs as plain magnitudes."""
    if model_name in FIELD_LINE_MODELS:
        return run_field_line_model(model_name, overrides)
    return model_outputs(model_name, MODELS[model_name](**apply_overrides(iterative_base, overrides)))


def case_failed(outputs: dict) -> tuple[bool, str]:
    """Return whether a case should be left out of the file, and why."""
    non_finite = [key for key, value in outputs.items() if not isinstance(value, bool) and not np.isfinite(value)]
    if "converged" in outputs and not outputs["converged"]:
        return True, "non-converged"
    if "model_success" in outputs and not outputs["model_success"]:
        return True, "non-converged"
    if non_finite:
        return True, f"non-finite outputs: {non_finite}"
    return False, ""
