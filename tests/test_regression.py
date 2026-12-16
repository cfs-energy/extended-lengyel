"""The stored models reproduce the pinned regression results."""

import pytest
from regression_common import MODEL_RETURN_KEYS, case_failed, compare_case, evaluate_case, load_stored_results
from update_regression_results import build_case_grids

RESULTS = load_stored_results()
CASES = [
    pytest.param(model_name, case, id=f"{model_name}-{index}")
    for model_name, spec in RESULTS["models"].items()
    for index, case in enumerate(spec["cases"])
]


@pytest.mark.parametrize("model_name", RESULTS["models"])
def test_stored_cases_cover_the_grid_and_every_output(model_name: str):
    """Each model stores every case of its grid (or lists it as skipped) with exactly its output keys, so deleting one is a failure."""
    grid = build_case_grids()[model_name]
    skipped = [case["overrides"] for case in RESULTS["metadata"]["skipped_cases"] if case["model"] == model_name]
    stored = RESULTS["models"][model_name]["cases"]
    assert [case["overrides"] for case in stored] == [overrides for overrides in grid if overrides not in skipped]
    assert all(overrides in grid for overrides in skipped)
    assert all(set(case["outputs"]) == set(MODEL_RETURN_KEYS[model_name]) for case in stored)


@pytest.mark.parametrize(("model_name", "case"), CASES)
def test_stored_case(model_name: str, case: dict, base_kwargs: dict):
    """Re-run one stored case and compare at rtol 1e-5, with boolean outputs matched exactly."""
    mismatches = compare_case(evaluate_case(model_name, case["overrides"], base_kwargs), case["outputs"])
    assert not mismatches, mismatches


@pytest.mark.parametrize("case", RESULTS["metadata"]["skipped_cases"], ids=lambda case: case["model"])
def test_skipped_cases_still_fail(case: dict, base_kwargs: dict):
    """A point left out because it did not converge must still fail, rather than return a number."""
    assert case_failed(evaluate_case(case["model"], case["overrides"], base_kwargs))[0]
