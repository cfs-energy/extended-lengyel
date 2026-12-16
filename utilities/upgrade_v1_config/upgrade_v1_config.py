"""Upgrade a case file written for extended_lengyel 1.x to the names of 2.0.

Nothing in the package uses this folder, so deleting it removes the tool.
"""

import warnings
from pathlib import Path
from typing import Any

import cfspopcon
import click
import yaml
from cfspopcon.unit_handling import Quantity, default_unit

_HERE = Path(__file__).parent
_NAMES = yaml.safe_load((_HERE / "v1_to_v2_names.yaml").read_text())
_SUGGESTIONS = yaml.safe_load((_HERE / "v2_input_suggestions.yaml").read_text())


def _records(kind: str) -> list[dict]:
    return [record for record in _NAMES if record["kind"] == kind]


INPUT_RENAMES = {record["old"]: record["new"] for record in _records("input") if record["new"]}
REMOVED_INPUTS = {record["old"] for record in _records("input") if not record["new"]}
ALGORITHM_RENAMES = {record["old"]: record["new"] for record in _records("algorithm") if record["new"] and "replace_with" not in record}
UNIT_CHANGES = {record["old"]: record for record in _records("input") if record.get("v1_default_units") and record["new"]}
REPLACEMENTS = {record["old"]: record for record in _records("algorithm") if record.get("replace_with")}
DROPPED_ALGORITHMS = {
    record["old"]: record.get("note") or "the 2.0 model returns this output" for record in _records("algorithm") if record.get("drop")
}


def _convert_bare_numbers(old: str, value: Any, where: str) -> Any:
    """Convert a bare number (or the min and max of a grid) from the 1.x to the 2.0 default unit, with a warning.

    A value that carries units is returned unchanged: the 1.x default unit applies only when none is given.
    """
    if isinstance(value, dict):
        return {key: _convert_bare_numbers(old, item, where) if key in ("min", "max") else item for key, item in value.items()}
    if isinstance(value, list):
        return [_convert_bare_numbers(old, item, where) for item in value]
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return value
    try:
        number = float(value)
    except ValueError:
        return value

    record = UNIT_CHANGES[old]
    old_units, new_units = record["v1_default_units"], default_unit(record["new"])
    converted = float(Quantity(number, old_units).to(new_units).magnitude)
    warnings.warn(
        f"{where}: '{old}' = {value} has no units, so it is read in the 1.x default unit {old_units} "
        f"and written as {converted:.12g} {new_units}, the 2.0 default unit of '{record['new']}'. Give the value units to avoid this.",
        UserWarning,
        stacklevel=2,
    )
    return converted


def _rename_keys(section: dict, where: str, problems: list[str]) -> dict:
    """Rename the 1.x keys of one mapping. The new name wins when both are present."""
    renamed = {}
    for key, value in section.items():
        if key in REMOVED_INPUTS:
            problems.append(f"{where}: '{key}' has no 2.0 equivalent")
        new = INPUT_RENAMES.get(key, key)
        if new != key and new in section:
            continue
        renamed[new] = _convert_bare_numbers(key, value, where) if key in UNIT_CHANGES else value
    return renamed


def _upgrade_algorithms(algorithms: list[str], problems: list[str]) -> list[str]:
    """Rename, replace and drop algorithms, and report the ones 2.0 does not have."""
    upgraded: list[str] = []
    for old in algorithms:
        if old in DROPPED_ALGORITHMS:
            click.echo(f"Removed '{old}': {DROPPED_ALGORITHMS[old]}.")
            continue
        replacement = REPLACEMENTS.get(old)
        if replacement is not None:
            click.echo(f"Replaced '{old}' by '{replacement['new']}': {replacement.get('note', '')}.")
            names = replacement["replace_with"]
        else:
            names = (ALGORITHM_RENAMES.get(old, old),)
        for new in names:
            if new not in cfspopcon.registry:
                problems.append(f"algorithms: '{old}' has no 2.0 equivalent")
            elif new not in upgraded:
                upgraded.append(new)
    return upgraded


def upgrade_config(raw: dict) -> tuple[dict, list[str]]:
    """Convert a loaded 1.x case file.

    Args:
        raw: the case file as loaded from YAML.

    Returns:
        The 2.0 case and the list of entries that could not be upgraded.
    """
    problems: list[str] = []
    upgraded = _rename_keys(raw, "top level", problems)
    for section in ("input", "grid"):
        if isinstance(upgraded.get(section), dict):
            upgraded[section] = _rename_keys(upgraded[section], section, problems)
    if upgraded.get("algorithms"):
        upgraded["algorithms"] = _upgrade_algorithms(upgraded["algorithms"], problems)
    return upgraded, problems


def _describe_default(value: Any) -> str:
    """Format a model default for the suggestions."""
    if value is None:
        return "none (left unset)"
    if isinstance(value, Quantity):
        return f"{value.magnitude:.6g} {value.units}"
    return str(value)


def suggest_missing_inputs(upgraded: dict) -> list[str]:
    """List every input the algorithms of an upgraded case take but the case does not set.

    Each line gives the model default, or says that none exists, and how to obtain the actual value
    (v2_input_suggestions.yaml).
    """
    if not upgraded.get("algorithms"):
        return []
    algorithm = cfspopcon.CompositeAlgorithm.from_list(upgraded["algorithms"])
    provided = {*upgraded, *(upgraded.get("input") or {}), *(upgraded.get("grid") or {})}
    defaults = {key: member.default_values[key] for member in reversed(algorithm.algorithms) for key in member.default_keys}
    missing = sorted(set(algorithm.input_keys) - provided, key=lambda key: (key in defaults, key))
    return [
        f"{key}: {'default ' + _describe_default(defaults[key]) if key in defaults else 'required, no default'}; "
        f"to compute: {_SUGGESTIONS.get(key, 'no suggestion recorded')}"
        for key in missing
    ]


@click.command()
@click.argument("v1_file", type=click.Path(exists=True))
@click.argument("v2_file", type=click.Path(exists=False))
def upgrade_v1_config(v1_file: str, v2_file: str) -> None:
    """Write V2_FILE, the case file V1_FILE of extended_lengyel 1.x with the names of 2.0.

    Exits with an error, and writes nothing, if the case uses an algorithm or an input that 2.0 does not have.
    """
    output = Path(v2_file).absolute()
    if output.exists():
        click.confirm(f"{output} already exists. Overwrite?", abort=True)

    cfspopcon.register_plugin("extended_lengyel")
    upgraded, problems = upgrade_config(yaml.safe_load(Path(v1_file).read_text()))
    if problems:
        raise click.ClickException("cannot upgrade:\n" + "\n".join(f"  {problem}" for problem in problems))

    output.write_text(yaml.dump(upgraded, sort_keys=False))
    click.echo("Comments were not carried over.")
    if suggestions := suggest_missing_inputs(upgraded):
        click.echo("Inputs the upgraded case does not set (the default applies where one is given):")
        for suggestion in suggestions:
            click.echo(f"  {suggestion}")


if __name__ == "__main__":
    upgrade_v1_config()
