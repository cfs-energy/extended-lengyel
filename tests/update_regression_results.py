"""Regenerate the stored regression results.

The extended Lengyel models, the Kallenbach model and the spatial Lengyel model
each have a file under ``tests/regression_results``, which ``test_regression.py``
compares the current models against. This script overwrites those files.

Usage (from the repo root)::

    poetry run python tests/update_regression_results.py

Only run it after an intentional behavior change. Non-converged cases are
dropped and listed in ``metadata.skipped_cases``.
"""

import json
import sys
from pathlib import Path

import numpy as np

# This file is run as a program, so pytest's pythonpath does not apply.
sys.path.insert(0, str(Path(__file__).parent))

from regression_common import (
    REGRESSION_GROUPS,
    FIELD_LINE_MODELS,
    MODELS,
    build_atomic_interpolators,
    build_base_kwargs,
    case_failed,
    evaluate_case,
    regression_path,
)


def _field_line_grid() -> list[dict]:
    """Target temperature, seed concentration and target heat flux around the notebook case.

    The ranges sit inside the scan that compares the spatial Lengyel model with Kallenbach,
    coarsened to a grid small enough to re-run in the regression test.
    """
    return [
        dict(
            target_electron_temp=target_electron_temp,
            seed_impurity_concentration=seed_impurity_concentration,
            heat_flux_perp_to_target=heat_flux_perp_to_target,
        )
        for target_electron_temp in (2.34, 5.0, 10.0)
        for seed_impurity_concentration in (0.01, 0.04)
        for heat_flux_perp_to_target in (0.5, 2.3, 10.0)
    ]


def build_case_grids() -> dict[str, list[dict]]:
    """Per-model lists of input overrides (plain magnitudes, units per OVERRIDE_UNITS)."""
    grids: dict[str, list[dict]] = {model: [] for model in (*MODELS, *FIELD_LINE_MODELS)}

    for target_electron_temp in [1.5, 2.34, 5.0, 10.0, 20.0]:
        for separatrix_electron_density in [2.5, 3.3]:
            grids["inverse"].append(
                dict(target_electron_temp=target_electron_temp, separatrix_electron_density=separatrix_electron_density)
            )
    for power_crossing_separatrix in [4.0, 8.0]:
        grids["inverse"].append(
            dict(
                target_electron_temp=2.34,
                separatrix_electron_density=3.3,
                power_crossing_separatrix=power_crossing_separatrix,
            )
        )

    for seed_impurity_concentration in [0.01, 0.038, 0.06, 0.10]:
        for separatrix_electron_density in [2.5, 3.3]:
            grids["forward"].append(
                dict(seed_impurity_concentration=seed_impurity_concentration, separatrix_electron_density=separatrix_electron_density)
            )
    for power_crossing_separatrix in [4.0, 8.0]:
        grids["forward"].append(
            dict(
                seed_impurity_concentration=0.038,
                separatrix_electron_density=3.3,
                power_crossing_separatrix=power_crossing_separatrix,
            )
        )

    for target_electron_temp in [2.34, 5.0, 10.0]:
        for target_neutral_pressure in [1.0, 2.0, 5.0]:
            grids["inverse_pdiv"].append(dict(target_electron_temp=target_electron_temp, target_neutral_pressure=target_neutral_pressure))

    for seed_impurity_concentration in [0.02, 0.038, 0.06]:
        for target_neutral_pressure in [1.0, 2.0, 5.0]:
            grids["forward_pdiv"].append(
                dict(seed_impurity_concentration=seed_impurity_concentration, target_neutral_pressure=target_neutral_pressure)
            )
    # Higher pressures only converge at low impurity fraction; add convergent points at 2 Pa
    for seed_impurity_concentration in [0.005, 0.01, 0.015]:
        grids["forward_pdiv"].append(dict(seed_impurity_concentration=seed_impurity_concentration, target_neutral_pressure=2.0))
    # 2% at 2 Pa sits past the detachment cliff and does not converge; pin the nearest convergent pressure instead
    grids["forward_pdiv"].append(dict(seed_impurity_concentration=0.02, target_neutral_pressure=1.5))

    field_line = _field_line_grid()
    grids["kallenbach"] = field_line
    grids["spatial_lengyel"] = [dict(case) for case in field_line]
    return grids


def generate() -> dict[str, dict]:
    """Run every model and assemble one regression document per file."""
    known = set(MODELS) | set(FIELD_LINE_MODELS)
    grouped = {model_name for names in REGRESSION_GROUPS.values() for model_name in names}
    if known != grouped:
        missing = ", ".join(sorted(known ^ grouped))
        raise RuntimeError(f"Regression groups do not match the models: {missing}")

    iterative_base = dict(build_base_kwargs(), **build_atomic_interpolators())
    grids = build_case_grids()

    skipped_cases = []
    models = {}
    for model_name, overrides_grid in grids.items():
        cases = []
        for overrides in overrides_grid:
            # SciPy's BDF stepper underflows while integrating the field-line models; that is not a failed case.
            if model_name in FIELD_LINE_MODELS:
                outputs = evaluate_case(model_name, overrides, iterative_base)
            else:
                with np.errstate(over="raise", under="raise"):
                    outputs = evaluate_case(model_name, overrides, iterative_base)
            failed, reason = case_failed(outputs)
            if failed:
                skipped_cases.append(dict(model=model_name, overrides=overrides, reason=reason))
                continue
            cases.append(dict(overrides=overrides, outputs=outputs))
        models[model_name] = dict(cases=cases)

    documents = {}
    for group, model_names in REGRESSION_GROUPS.items():
        documents[group] = dict(
            metadata=dict(skipped_cases=[skip for skip in skipped_cases if skip["model"] in model_names]),
            models={model_name: models[model_name] for model_name in model_names},
        )
    return documents


def main() -> int:
    """Overwrite the committed regression files from the current models."""
    generated = generate()
    n_cases = sum(len(model["cases"]) for document in generated.values() for model in document["models"].values())
    skipped_cases = [skip for document in generated.values() for skip in document["metadata"]["skipped_cases"]]
    print(f"Generated {n_cases} cases ({len(skipped_cases)} skipped)")
    for skip in skipped_cases:
        print(f"  skipped: {skip}")

    regression_path("extended_lengyel").parent.mkdir(exist_ok=True)
    for group, document in generated.items():
        path = regression_path(group)
        path.write_text(json.dumps(document, indent=2) + "\n")
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
