"""The bifurcation scan of input.yml agrees with the inverse model, orders its roots, and the command writes a figure."""

from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from extended_lengyel import steady_state_figure
from extended_lengyel.steady_state_figure import plot_bifurcation_cli, scan_bifurcation

CASE = Path(__file__).parents[1] / "input.yml"
INVERSE_MODEL_SEED_PERCENT = 3.3358  # input.yml through run_inverse_extended_lengyel_model


@pytest.fixture(scope="module")
def scan():
    return scan_bifurcation(CASE, branch_points=6, field_shape=(6, 6))


def test_cold_root_seeding_matches_the_inverse_model_and_falls_with_density(scan):
    """The case's seed fraction is the inverse model's, and more density needs less seeding until none is needed."""
    assert 100.0 * scan.case_concentration == pytest.approx(INVERSE_MODEL_SEED_PERCENT, rel=1e-4)
    finite = scan.concentration[np.isfinite(scan.concentration)]
    assert finite.size >= 2
    assert np.all(np.diff(finite) < 0.0)
    assert np.isnan(scan.concentration[-1])  # at the no-seeding density a cold root needs no seeding at all


def test_hot_root_lies_above_the_unstable_root_until_they_merge_at_the_boundary(scan):
    """Along the branch hot > unstable > cold, and the last point is the multiple-roots boundary where the two coincide."""
    assert scan.multiple_roots_boundary is not None
    hot, unstable = scan.hot[:-1], scan.unstable[:-1]
    assert np.all(hot > unstable)
    assert np.all(unstable > scan.case_temperature)
    assert scan.branch_density[-1] == scan.multiple_roots_boundary.separatrix_electron_density
    assert scan.hot[-1] == scan.unstable[-1] == scan.multiple_roots_boundary.target_electron_temp


def test_command_writes_a_png(scan, tmp_path, monkeypatch):
    """The command plots the scan and reports the seeding at the case density."""
    monkeypatch.setattr(steady_state_figure, "scan_bifurcation", lambda config_file: scan)
    output_file = tmp_path / "figures" / "roots.png"
    result = CliRunner().invoke(plot_bifurcation_cli, [str(CASE), str(output_file), "--title", "roots"])

    assert result.exit_code == 0, result.output
    assert output_file.read_bytes().startswith(b"\x89PNG")
    assert "3.34%" in result.output
