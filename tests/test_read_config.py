"""read_config warns about the supplied keys the selected algorithm does not take."""

import pytest

from extended_lengyel.config import read_config


@pytest.fixture
def case_file(tmp_path):
    """A case file with one input the algorithm takes and one it does not."""
    path = tmp_path / "config.yml"
    path.write_text("base:\n  major_radius: 1.65 m\n  stale_input: 3.0\n")
    return path


def test_unused_keys_warn_by_default(case_file):
    """The warning names the key the algorithm does not take."""
    with pytest.warns(UserWarning, match="stale_input"):
        selected = read_config(case_file, elements=["base"], keys=["major_radius"])

    assert list(selected) == ["major_radius"]


def test_opting_out_and_selecting_everything_do_not_warn(case_file):
    """warn_if_unused=False and keys=None raise no warning (pytest turns warnings into errors)."""
    read_config(case_file, elements=["base"], keys=["major_radius"], warn_if_unused=False)
    read_config(case_file, elements=["base"])


def test_impurity_entries_added_by_read_config_are_not_reported(case_file):
    """Only keys that the case or the overrides supplied can be unused, not the impurity arrays read_config always adds."""
    read_config(case_file, elements=["base"], keys=["major_radius", "stale_input"])
