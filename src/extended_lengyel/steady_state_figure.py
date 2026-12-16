"""Bifurcation figure for the extended Lengyel model.

At the case file's target temperature the inverse model gives the seed fraction c_z(n_sep) that holds a cold root.
The forward model then finds every steady state at that c_z. The background is the inverse-model seed-impurity
density n_e,t * c_z over (n_sep, T_t); the dashed line is the unseeded target temperature.

    xlengyel-plot-bifurcation input.yml steady_state_roots.png
"""

import sys
from dataclasses import astuple, dataclass, replace
from pathlib import Path

import click
import matplotlib
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

from .cli import build_case_dataset
from .iterative_solver.constants import n20_to_m3
from .iterative_solver.inverse_root import PowerBalance
from .iterative_solver.physics import calc_sheath_electron_density, calc_ion_sound_speed
from .iterative_solver.solver import ModelInputs
from .steady_states import (
    MultipleRootsBoundary,
    find_multiple_roots_boundary,
    find_steady_state_roots,
    find_no_seeding_boundary,
    bracket_inverse_seed_fraction,
    model_inputs_from_dataset,
)

DENSITY_MIN = 1.0e19  # m^-3
DENSITY_MAX = 2.0e20  # m^-3, upper search limit of the no-seeding density
TEMPERATURE_RANGE = (1.0, 300.0)  # eV, of the inverse-model background
# Contours of n_e,t * c_z in units of 10^19 m^-3; levels outside the field are dropped.
CONTOUR_LEVELS = (0.01, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 10.0, 20.0)
PERCENT_TICKS = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
# The density axis runs to this multiple of the no-seeding density, so the unseeded line is seen to meet the cold root.
DENSITY_MARGIN = 1.05
BRANCH_POINTS = 24
FIELD_SHAPE = (28, 32)  # densities, temperatures


@dataclass(frozen=True)
class BifurcationScan:
    """Everything the figure draws. Densities in m^-3, temperatures in eV, ``concentration`` the dimensionless seed fraction."""

    case_name: str
    case_density: float
    case_temperature: float
    case_concentration: float
    no_seeding_density: float | None
    multiple_roots_boundary: MultipleRootsBoundary | None
    # Cold-root seeding along density, for the top axis.
    density: np.ndarray
    concentration: np.ndarray
    # Hot and unstable roots at the seeding above, up to where they merge.
    branch_density: np.ndarray
    hot: np.ndarray
    unstable: np.ndarray
    # Inverse-model n_e,t * c_z (m^-3) over (temperature, field_density), and the unseeded roots (cold, hot, unstable) there.
    field_density: np.ndarray
    field_temperature: np.ndarray
    impurity_density: np.ndarray
    unseeded: np.ndarray


def scan_bifurcation(
    config_file: str | Path, branch_points: int = BRANCH_POINTS, field_shape: tuple[int, int] = FIELD_SHAPE
) -> BifurcationScan:
    """Scan a case file: cold-root seeding, the hot and unstable roots, the unseeded line and the inverse-model field."""
    ds = build_case_dataset(Path(config_file))
    p = model_inputs_from_dataset(ds)
    t_case, n_case = p.require("target_electron_temp"), p.require("separatrix_electron_density") * n20_to_m3
    n_zero = find_no_seeding_boundary(p, t_case, (DENSITY_MIN, DENSITY_MAX))
    n_max = DENSITY_MARGIN * n_zero if n_zero else DENSITY_MAX
    boundary = find_multiple_roots_boundary(p, t_case, (DENSITY_MIN, n_zero or DENSITY_MAX))

    density = np.geomspace(DENSITY_MIN, n_zero or DENSITY_MAX, branch_points)
    concentration = np.array([bracket_inverse_seed_fraction(p, n, t_case) for n in density])
    # The boundary point closes the curve, where a scan cannot resolve two near-equal roots.
    branch_density = (
        np.append(density[density < boundary.separatrix_electron_density], boundary.separatrix_electron_density)
        if boundary
        else density[:0]
    )
    branch_roots = [find_steady_state_roots(p, n, bracket_inverse_seed_fraction(p, n, t_case)) for n in branch_density[:-1]]
    roots = np.array([(r.hot, r.unstable) for r in branch_roots]).reshape(-1, 2)
    roots = np.vstack([roots, [boundary.target_electron_temp] * 2]) if boundary else roots

    field_density = np.geomspace(DENSITY_MIN, n_max, field_shape[0])
    field_temperature = np.geomspace(*TEMPERATURE_RANGE, field_shape[1])
    return BifurcationScan(
        case_name=Path(config_file).name,
        case_density=n_case,
        case_temperature=t_case,
        case_concentration=bracket_inverse_seed_fraction(p, n_case, t_case),
        no_seeding_density=n_zero,
        multiple_roots_boundary=boundary,
        density=density,
        concentration=concentration,
        branch_density=branch_density,
        hot=roots[:, 0],
        unstable=roots[:, 1],
        field_density=field_density,
        field_temperature=field_temperature,
        impurity_density=_impurity_density(p, field_density, field_temperature),
        unseeded=np.array([astuple(find_steady_state_roots(p, n, 0.0)) for n in field_density]),
    )


def _impurity_density(p: ModelInputs, densities: np.ndarray, temperatures: np.ndarray) -> np.ndarray:
    """Map n_e,t * c_z (m^-3) over (temperature, density); NaN where the seed-fraction solve finds no positive c_z.

    n_e,t comes from the sheath relation at the target heat flux of the steady state, so no loop run is needed.
    """
    field = np.full((temperatures.size, densities.size), np.nan)
    for j, density in enumerate(densities):
        for i, temperature in enumerate(temperatures):
            seed_fraction = bracket_inverse_seed_fraction(p, density, float(temperature))
            if not seed_fraction > 0.0:
                continue
            q = replace(p, separatrix_electron_density=density / n20_to_m3, target_electron_temp=float(temperature))
            balance = PowerBalance.at(q, float(temperature))
            at_seed_fraction = balance.required_c(seed_fraction)
            if at_seed_fraction is None:
                continue
            target_q_parallel = (1.0 - balance.losses.power) * at_seed_fraction.q_parallel_at_cc_interface
            sound_speed = calc_ion_sound_speed(
                temperature,
                p.target_ratio_of_ion_to_electron_temp,
                p.target_ratio_of_electron_to_ion_density,
                p.average_ion_mass,
                p.target_ion_adiabatic_index,
            )
            target_density = calc_sheath_electron_density(
                target_q_parallel, temperature, sound_speed, p.sheath_heat_transmission_factor, p.target_mach_number
            )
            field[i, j] = target_density * seed_fraction
    return field


def plot_steady_state_branches(scan: BifurcationScan, title: str | None = None):
    """Draw the bifurcation figure of one scan and return it; ``title`` defaults to one naming the case file."""
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"mathtext.default": "regular", "axes.formatter.use_mathtext": True}):
        fig, ax = plt.subplots(figsize=(8.4, 5.6))
        x_max = scan.field_density[-1]
        n_unit = 1e19
        field = scan.impurity_density / n_unit
        levels = [level for level in CONTOUR_LEVELS if np.nanmin(field) < level < np.nanmax(field)]
        contours = ax.contour(scan.field_density / n_unit, scan.field_temperature, field, levels=levels, colors="0.45", linewidths=0.8)
        ax.clabel(contours, fmt="%g", fontsize=8)
        ax.plot([], [], color="0.45", lw=0.8, label=r"$n_{e,t} c_z$ [$10^{19}$ m$^{-3}$]")
        label = r"unseeded $T_{e,t}$"
        for column in scan.unseeded.T:
            if np.isfinite(column).any():
                ax.plot(scan.field_density / n_unit, column, "k--", lw=1.6, label=label)
                label = None
        branches = (
            ("cold root (stable)", "#1f4e9b", "o", "-", scan.density, np.full(scan.density.shape, scan.case_temperature)),
            ("hot root (stable)", "#b22222", "s", "-", scan.branch_density, scan.hot),
            ("unstable root", "k", "^", "--", scan.branch_density, scan.unstable),
        )
        for label, color, marker, linestyle, x, y in branches:
            ax.plot(np.asarray(x) / n_unit, y, color=color, marker=marker, ls=linestyle, lw=1.6, ms=5, label=label)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(DENSITY_MIN / n_unit, x_max / n_unit)
        ax.set_ylim(TEMPERATURE_RANGE[0], np.nanmax(scan.unseeded[scan.field_density < x_max]))
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 4.0, 6.0), numticks=24))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"separatrix density $n_{e,\mathrm{sep}}$ [$10^{19}$ m$^{-3}$]")
        ax.set_ylabel(r"target $T_e$ [eV]")
        ax.set_title(title if title is not None else f"Bifurcation at fixed power, for case = {scan.case_name}")
        ax.grid(True, which="major", color="0.85", lw=0.6)
        ax.grid(True, which="minor", color="0.92", lw=0.4)
        ax.legend(loc="upper right", framealpha=0.92, fontsize=8)
        _add_concentration_axis(ax, scan)
        fig.tight_layout()
        return fig


def _add_concentration_axis(ax, scan: BifurcationScan) -> None:
    """Add a top axis of cold-root seed concentration in percent; c_z falls with density, so high concentration is on the left."""
    good = np.isfinite(scan.concentration)
    percent, density = scan.concentration[good] * 100.0, scan.density[good] / 1e19
    ticks = [tick for tick in PERCENT_TICKS if percent.min() <= tick <= percent.max()]
    top = ax.twiny()
    top.set_xscale("log")
    top.set_xlim(ax.get_xlim())
    # Percent is decreasing along density, so interpolate on the reversed arrays; logs keep the coarse grid accurate.
    top.set_xticks(np.exp(np.interp(np.log(ticks), np.log(percent)[::-1], np.log(density)[::-1])), [f"{tick:g}" for tick in ticks])
    top.xaxis.set_minor_locator(NullLocator())
    top.set_xlabel("seed concentration [%]")


@click.command()
@click.argument("config_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output_file", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--title", default=None, help="Figure title; defaults to one naming the case file.")
def plot_bifurcation_cli(config_file: Path, output_file: Path, title: str | None) -> None:
    """Plot hot, cold and unstable target-temperature roots for a case file.

    Args:
        config_file: YAML case file, in the same form as input.yml.
        output_file: PNG path to write. An existing file is overwritten.
        title: Figure title; defaults to one naming the case file.
    """
    import matplotlib.pyplot as plt

    scan = scan_bifurcation(config_file)
    figure = plot_steady_state_branches(scan, title)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=160, bbox_inches="tight")
    plt.close(figure)
    seeding = f"{scan.case_concentration * 100:.3g}%" if np.isfinite(scan.case_concentration) else "unavailable"
    click.echo(f"{config_file.stem}: cold-root seeding at {scan.case_density / 1e19:.3g}e19 m^-3 is {seeding}. Wrote {output_file}.")


if __name__ == "__main__":
    plot_bifurcation_cli()
