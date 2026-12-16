"""The command line runs the repository case file, and registration exposes the four solvers."""

from pathlib import Path

import cfspopcon
import pytest
import yaml
from cfspopcon import input_file_handling
from cfspopcon.unit_handling import Quantity
from click.testing import CliRunner

from extended_lengyel.cli import run_extended_lengyel, run_extended_lengyel_cli

REPO = Path(__file__).parents[1]


def test_registration_exposes_the_four_solvers(registered_plugin_algorithms):
    """register_plugin("extended_lengyel") adds the forward and inverse models, with and without a fixed neutral pressure."""
    for name in (
        "run_forward_extended_lengyel_model",
        "run_forward_extended_lengyel_model_with_fixed_neutral_pressure",
        "run_inverse_extended_lengyel_model",
        "run_inverse_extended_lengyel_model_with_fixed_neutral_pressure",
    ):
        assert name in registered_plugin_algorithms


def test_every_solver_returns_separatrix_electron_temp(registered_plugin_algorithms):
    """All five iterative models expose the separatrix electron temperature, just before the status tail."""
    for name in (
        "run_forward_extended_lengyel_model",
        "run_forward_extended_lengyel_model_all_roots",
        "run_forward_extended_lengyel_model_with_fixed_neutral_pressure",
        "run_inverse_extended_lengyel_model",
        "run_inverse_extended_lengyel_model_with_fixed_neutral_pressure",
    ):
        keys = cfspopcon.registry[name].return_keys
        assert name in registered_plugin_algorithms
        assert keys.index("separatrix_electron_temp") == keys.index("solver_status") - 1


def test_repository_case_writes_the_impurity_concentration(tmp_path):
    """input.yml is run as a user would run it, and the nitrogen and argon concentrations keep the 1:0.05 ratio."""
    output_file = tmp_path / "output.yml"
    run_extended_lengyel(REPO / "input.yml", output_file)
    output = yaml.safe_load(output_file.read_text())
    concentrations = output["impurity_concentration"]["seed_impurity"]

    assert output["converged"] is True
    assert concentrations["Argon"] == concentrations["Nitrogen"] * 0.05


def test_a_plugins_list_without_this_package_still_registers_it(tmp_path, monkeypatch):
    """The CLI registers extended_lengyel first even when the file's plugins omit it, so the case still runs."""
    registered = []
    real_register_plugin = input_file_handling.register_plugin
    monkeypatch.setattr(input_file_handling, "register_plugin", lambda name: registered.append(name) or real_register_plugin(name))
    case = yaml.safe_load((REPO / "input.yml").read_text())
    case["plugins"] = []
    case_file = tmp_path / "case.yml"
    case_file.write_text(yaml.dump(case))
    output_file = tmp_path / "output.yml"

    run_extended_lengyel(case_file, output_file)

    assert registered == ["extended_lengyel"]
    assert yaml.safe_load(output_file.read_text())["converged"] is True


def test_command_line_override_beats_the_case_file_and_warmer_targets_need_less_seeding(tmp_path):
    """-d replaces an input.yml value, with its unit, and a 5 eV target needs less seed impurity than 2.34 eV."""
    seeding = {}
    for target in ("2.34 eV", "5 eV"):
        output_file = tmp_path / f"{target.split()[0]}.yml"
        result = CliRunner().invoke(
            run_extended_lengyel_cli, [str(REPO / "input.yml"), str(output_file), "-d", "target_electron_temp", target]
        )
        assert result.exit_code == 0, result.output
        output = yaml.safe_load(output_file.read_text())
        assert Quantity(output["target_electron_temp"]) == Quantity(target)
        seeding[target] = float(output["seed_impurity_concentration"].split()[0])

    assert seeding["5 eV"] < seeding["2.34 eV"]


def test_case_without_a_required_input_names_it(tmp_path):
    """A case file missing plasma_current fails with a KeyError naming it, not a deep solver error."""
    case = yaml.safe_load((REPO / "input.yml").read_text())
    del case["input"]["plasma_current"]
    case_file = tmp_path / "case.yml"
    case_file.write_text(yaml.dump(case))

    with pytest.raises(KeyError, match="plasma_current"):
        run_extended_lengyel(case_file, tmp_path / "output.yml")
