"""upgrade_v1_config rewrites a 1.x case file, and refuses an algorithm 2.0 does not have."""

from pathlib import Path

import cfspopcon
import pytest
import yaml
from cfspopcon.algorithm_class import Algorithm
from click.testing import CliRunner

from extended_lengyel.cli import run_extended_lengyel
from upgrade_v1_config import (
    _SUGGESTIONS,
    ALGORITHM_RENAMES,
    INPUT_RENAMES,
    REPLACEMENTS,
    suggest_missing_inputs,
    upgrade_config,
    upgrade_v1_config,
)

V1_INPUT = Path(__file__).parent / "v1_input.yml"


@pytest.fixture(scope="module", autouse=True)
def registered_plugin():
    """Register the package: the 2.0 names are checked against its algorithms."""
    cfspopcon.register_plugin("extended_lengyel")


def test_upgraded_v1_case_runs(tmp_path):
    """The shipped 1.x input.yml upgrades, and the upgraded file converges."""
    v2_file = tmp_path / "v2.yml"
    result = CliRunner().invoke(upgrade_v1_config, [str(V1_INPUT), str(v2_file)])

    assert result.exit_code == 0, result.output
    assert "run_inverse_extended_lengyel_model" in yaml.safe_load(v2_file.read_text())["algorithms"]
    output = tmp_path / "output.yml"
    run_extended_lengyel(v2_file, output)
    assert yaml.safe_load(output.read_text())["converged"] is True


def test_removed_algorithm_exits_without_writing(tmp_path):
    """run_basic_lengyel_model is named in the error, and no file is written."""
    v1_file = tmp_path / "v1.yml"
    v1_file.write_text("algorithms:\n  - set_radas_dir\n  - run_basic_lengyel_model\n")
    v2_file = tmp_path / "v2.yml"
    result = CliRunner().invoke(upgrade_v1_config, [str(v1_file), str(v2_file)])

    assert result.exit_code != 0
    assert "run_basic_lengyel_model" in result.output
    assert not v2_file.exists()


def test_rename_table_targets_exist():
    """Every 2.0 name in v1_to_v2_names.yaml is a registered algorithm or a variable of one, so a rename cannot point at nothing."""
    variables = {key for algorithm in Algorithm.instances.values() for key in (*algorithm.input_keys, *algorithm.return_keys)}
    targets = {*ALGORITHM_RENAMES.values(), *(name for record in REPLACEMENTS.values() for name in record["replace_with"])}

    assert targets <= Algorithm.instances.keys()
    assert set(INPUT_RENAMES.values()) <= variables


def test_upgrade_renames_each_section_and_reports_what_it_cannot_port():
    """Keys are renamed in the top level, input and grid; the 2.0 name wins a clash; removed inputs and algorithms are reported."""
    upgraded, problems = upgrade_config(
        {
            "ion_mass": "2 amu",
            "input": {"divertor_broadening_factor": 4.0, "heat_flux_broadening_factor": 3.0, "iterations_for_alphat": 5},
            "grid": {"divertor_broadening_factor": {"min": 1, "max": 2, "num": 3}},
            "algorithms": ["set_radas_dir", "calc_heat_flux_perp_to_target", "run_basic_lengyel_model"],
        }
    )

    assert upgraded["average_ion_mass"] == "2 amu"
    assert upgraded["input"] == {"heat_flux_broadening_factor": 3.0, "iterations_for_alphat": 5}
    assert upgraded["grid"] == {"heat_flux_broadening_factor": {"min": 1, "max": 2, "num": 3}}
    assert upgraded["algorithms"] == ["set_radas_dir"]
    assert sorted(problems) == [
        "algorithms: 'run_basic_lengyel_model' has no 2.0 equivalent",
        "input: 'iterations_for_alphat' has no 2.0 equivalent",
    ]


def test_unset_inputs_are_listed_with_default_and_recipe(tmp_path):
    """The upgrade prints each input the case leaves unset, with the model default and how to compute the real value."""
    result = CliRunner().invoke(upgrade_v1_config, [str(V1_INPUT), str(tmp_path / "v2.yml")])

    assert result.exit_code == 0, result.output
    assert "  wall_temperature: default 300 kelvin; to compute: " in result.output
    assert "  toroidal_flux_expansion: default 1 dimensionless; to compute: B_u / B_t = R_t / R_u" in result.output
    assert "  average_ion_mass:" not in result.output  # set by the 1.x ion_mass


def test_required_input_without_default_is_flagged():
    """An input with no model default is reported as required."""
    upgraded, _ = upgrade_config({"algorithms": ["run_inverse_extended_lengyel_model"], "input": {"major_radius": "1.65 m"}})

    suggestions = suggest_missing_inputs(upgraded)

    assert any(line.startswith("minor_radius: required, no default; to compute: ") for line in suggestions)
    assert not any(line.startswith("major_radius:") for line in suggestions)


@pytest.mark.parametrize("name", ["run_inverse_extended_lengyel_model", "run_forward_extended_lengyel_model"])
def test_every_solver_input_has_a_recipe(name):
    """v2_input_suggestions.yaml covers every input of the solver algorithms, so no suggestion reads 'no suggestion recorded'."""
    assert set(Algorithm.instances[name].input_keys) <= _SUGGESTIONS.keys()


def test_bare_numbers_are_converted_from_the_1x_default_units():
    """A bare value is read in the 1.x default unit and written in the 2.0 one, with a warning naming both."""
    with pytest.warns(UserWarning) as record:
        upgraded, problems = upgrade_config(
            {
                "input": {"electron_density_at_target": 1e20, "parallel_heat_flux_at_target": "2.5e9"},
                "grid": {"electron_density_at_target": {"min": 1e19, "max": "3e19", "num": 3}},
            }
        )

    assert problems == []
    assert upgraded["input"]["target_electron_density"] == pytest.approx(10.0, rel=1e-12)  # 1e20 m^-3 in 1e19 m^-3
    assert upgraded["input"]["target_q_parallel"] == pytest.approx(2.5, rel=1e-12)  # 2.5e9 W/m^2 in GW/m^2
    assert upgraded["grid"]["target_electron_density"] == {"min": pytest.approx(1.0), "max": pytest.approx(3.0), "num": 3}
    messages = [str(warning.message) for warning in record]
    assert any("'electron_density_at_target' = 1e+20 has no units" in m and "unit m**-3 and written as 10 " in m for m in messages)
    assert any("'parallel_heat_flux_at_target' = 2.5e9" in m and "unit W / m**2 and written as 2.5 " in m for m in messages)


def test_values_with_units_pass_through_unchanged():
    """A value that carries units is only renamed, and raises no warning (pytest turns warnings into errors)."""
    upgraded, _ = upgrade_config({"input": {"electron_density_at_target": "3.3e19/m^3", "parallel_heat_flux_at_target": "2 MW/m^2"}})

    assert upgraded["input"] == {"target_electron_density": "3.3e19/m^3", "target_q_parallel": "2 MW/m^2"}
