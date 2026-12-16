"""The convective-layer fit command reproduces the shipped coefficients, refuses a missing config and does not write non-finite coefficients."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from click.testing import CliRunner

from extended_lengyel import fit_convective_layer
from extended_lengyel.fit_convective_layer import CURVE_FIT_FILE, fit_convective_layer_cli


def test_missing_default_config_is_an_error(tmp_path, monkeypatch):
    """With no notebooks checkout and no --config-file, the command says which file is missing and writes nothing."""
    monkeypatch.setattr(fit_convective_layer, "DEFAULT_CONFIG_FILE", tmp_path / "missing_config.yml")
    output_file = tmp_path / "curve_fit.yml"
    result = CliRunner().invoke(fit_convective_layer_cli, ["--output-file", str(output_file)])

    assert result.exit_code != 0
    assert "missing_config.yml" in result.output
    assert not output_file.exists()


def test_non_finite_coefficients_are_not_written(tmp_path, monkeypatch):
    """A fit that returns NaN raises and leaves the output file unwritten."""
    coefficients = {"fmom_coeffs": {"amplitude": float("nan"), "width": 1.0, "shape": 1.0}}
    scan = xr.Dataset({fit_convective_layer.FITTED_VARIABLES["fmom"]: ("x", [0.1, 0.2])})
    monkeypatch.setattr(fit_convective_layer, "build_reference_scan_dataset", lambda config_file: scan)
    monkeypatch.setattr(fit_convective_layer, "determine_fmomc_and_fpowc_fit_functions", lambda ds, info=False: (coefficients, {}))
    output_file = tmp_path / "curve_fit.yml"

    result = CliRunner().invoke(
        fit_convective_layer_cli,
        ["--config-file", str(Path(__file__).parents[1] / "notebooks" / "config.yml"), "--output-file", str(output_file)],
    )

    assert result.exit_code != 0
    assert "non-finite" in result.output
    assert not output_file.exists()


def test_fit_command_reproduces_the_shipped_coefficients(tmp_path):
    """Rerunning the Kallenbach scan and fit on notebooks/config.yml gives the coefficients in curve_fit.yml."""
    output_file = tmp_path / "curve_fit.yml"
    result = CliRunner().invoke(fit_convective_layer_cli, ["--output-file", str(output_file)])

    assert result.exit_code == 0, result.output
    fitted, shipped = (yaml.safe_load(path.read_text()) for path in (output_file, CURVE_FIT_FILE))
    assert fitted.keys() == shipped.keys() == {"fmom_coeffs", "fpow_coeffs", "fdens_coeffs"}
    for name, coefficients in shipped.items():
        assert fitted[name] == pytest.approx(coefficients, rel=1e-5), name
    assert all(np.isfinite(list(c.values())).all() for c in fitted.values())
