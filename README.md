# Extended Lengyel model

[![DOI](https://img.shields.io/badge/DOI-10.1088%2F1741--4326%2Fade4d9-blue.svg)](http://doi.org/10.1088/1741-4326/ade4d9)
[![Licence](https://img.shields.io/badge/Software%20License-MIT-brightgreen)](LICENSE)
[![Build Status](https://github.com/cfs-energy/extended-lengyel/actions/workflows/workflow_actions.yml/badge.svg)](https://github.com/cfs-energy/extended-lengyel/actions)

![flowchart](.github/flowchart.png)

This project gives a Python implementation of the `extended Lengyel` model developed in [Body, Kallenbach and Eich, 2025, "A simple, accurate model for detachment access"](http://doi.org/10.1088/1741-4326/ade4d9). The project also reproduces the model presented in [Kallenbach et al., 2016, "Analytical calculations for impurity seeded  partially detached divertor conditions"](http://dx.doi.org/10.1088/0741-3335/58/4/045013).

The software can be found in the `src/extended_lengyel` folder. This contains the following modules
* `kallenbach_model`: the model introduced in Kallenbach et al., 2016, "Analytical calculations for impurity seeded  partially detached divertor conditions".
* `spatial_lengyel_model`: a version of the Lengyel model which does not switch to the temperature-integral form.
* `iterative_solver`: the extended Lengyel model discussed in the paper, with inverse and forward solves sharing a single iteration loop. The *inverse* solve finds the impurity concentration needed to reach a given target electron temperature; the *forward* solve finds the target electron temperature for a given impurity concentration.
* `iterative_solver.physics`: the single implementation of each formula, which the other modules call.

In addition to this, the software also has shared initialization and post-processing modules, as well as a module for interacting with data from OpenADAS using the [radas](https://github.com/cfs-energy/radas) library. The library is a [cfspopcon](https://github.com/cfs-energy/cfspopcon) plugin, which allows for straightforward unit-handling and scanning of input parameters. Importing `extended_lengyel` registers nothing. Call `cfspopcon.register_plugin("extended_lengyel")`, or list `extended_lengyel` under `plugins` in an input file, and its algorithms and the default units in `src/extended_lengyel/variables.yaml` become available alongside the built-in ones. Variable names follow cfspopcon's where the quantity is the same; `cc` names the conduction-convection interface and the convection layer between it and the target.

Version 2.0 renamed many variables, algorithms and modules: see [CHANGELOG.md](CHANGELOG.md). The 1.x names no longer work. Run `poetry run python utilities/upgrade_v1_config/upgrade_v1_config.py v1_input.yml v2_input.yml` to upgrade a 1.x case file. The published step-by-step model variants are removed; to compare against them, use 1.x.

The derivation of the uniform-heat-entry weight and the closed-form flux-expansion factor is in [docs/derivations/flux_expansion.md](docs/derivations/flux_expansion.md).

## Notebooks

The analysis in the paper is explained by two Jupyter notebooks in the `notebooks` folder. They use the shipped model, which includes divertor broadening, convective-layer losses, the Z_eff correction to the heat conductivity, and lambda_q(alpha_t).

1. `1.Developing_the_model.ipynb`: the Kallenbach et al. (2016) model as the reference; the Lengyel model upstream of the conduction-convection interface; the convection-layer fits in `src/extended_lengyel/curve_fit.yml`; the spatial Lengyel model with those fits; the extended Lengyel model against the Kallenbach model at the same separatrix power, density, and fixed lambda_q.
2. `2.Checking_the_model.ipynb`: the extended Lengyel model against the Kallenbach (2016) detachment scaling, the scaling of the detachment-onset impurity concentration with density and power, and ASDEX Upgrade #39520.

To interact with the notebooks, run `poetry run jupyter lab` in a terminal after following the installation instructions below.

To run all of the notebooks to generate the outputs, you can also `poetry run python notebooks/run_notebooks.py`.

The analysis in the notebooks is configured via the `notebooks/config.yml` file (which is read by `extended_lengyel.config.read_config`). This converts a list of unit-containing strings to [pint.Quantity](https://pint.readthedocs.io/en/stable/user/defining-quantities.html) objects. The notebooks do not modify the package. To regenerate the convective-layer fit stored in `src/extended_lengyel/curve_fit.yml`, run `poetry run xlengyel-fit-convective-layer`.

## Installation (for developers)

The extended Lengyel model can be installed using `poetry`, which can be installed via the [poetry installation guide](https://python-poetry.org/docs/#installation). Once you have poetry installed, installing the library should be as straightforward as
```bash
poetry install
poetry run radas
poetry run pytest
```

`radas` uses the default config shipped with the radas package and writes `./radas_dir` for every species that config defines data files for. The grid is 50 by 100, with `ne_tau` values `1e15`, `1e16`, `0.5e17`, `1e17` and `1e18` m^-3 s (radas stores them in ms). The default `reference_ne_tau` of `0.5 ms n20` selects `0.5e17`.

### Regression results

`tests/regression_results/` stores outputs on grids of inputs. `extended_lengyel.json` holds the four iterative models (forward, inverse and their `_with_fixed_neutral_pressure` variants). `kallenbach.json` and `spatial_lengyel.json` hold scalar outputs of those models; parallel profiles are not stored. `tests/test_regression.py` compares against the files within a relative tolerance of 1e-5.

Never regenerate the files to make a failing test pass: a difference means the model output moved. Only after a deliberate, reviewed physics change, run `poetry run python tests/update_regression_results.py` and commit the new JSON with that change.

## A quick-start example

If you want to use the extended Lengyel model to compute the impurity concentration for an experiment, you should be able to adapt the example below. We've added in-line comments to explain the steps.

```python
# The extended Lengyel model is a cfspopcon plugin. Registering it adds its algorithms and the
# default units in src/extended_lengyel/variables.yaml.
import cfspopcon
import extended_lengyel
cfspopcon.register_plugin("extended_lengyel")
# xarray (https://docs.xarray.dev/en/stable/) is used for storing results and scanning over parameters.
import xarray as xr
# cfspopcon unit handling is built using pint (https://pint.readthedocs.io/en/stable/index.html).
from cfspopcon.unit_handling import Quantity, ureg
# We use enumerators to constrain the atomic species which can be selected.
from cfspopcon.named_options import AtomicSpecies

# The first step is to declare which computations we want to perform. Instead of having a single function block, we break
# our analysis down into smaller 'algorithms'. These algorithms know the names and units of the input and output arguments.
# For instance, "build_seed_impurity_radiation_integral" defines the variable seed_impurity_radiation_integral, which is needed by
# "run_inverse_extended_lengyel_model". Units of each variable are declared in `variables.yaml`.
#
# To find an algorithm called "alg", search both cfspopcon and extended_lengyel for a function called "alg" with a
# @declare_algorithm decorator, or a CompositeAlgorithm.declare(..., name="alg").
algorithm = cfspopcon.CompositeAlgorithm.from_list([
    "set_radas_dir",
    "read_atomic_data",
    "build_seed_impurity_radiation_integral",
    "build_seed_impurity_mean_charge",
    # The model computes its own magnetic geometry, parallel heat flux and target quantities.
    "run_inverse_extended_lengyel_model",
])

# Declare the impurities you want to seed. Mixed seeding is allowed.
seed_impurity_species = ["Nitrogen", "Argon"]
seed_impurity_weights = [1.0, 0.05]

# We need to store our impurity concentrations in xr.DataArray objects.
# We can do this using helper routines.
seed_impurity_species, seed_impurity_weights = extended_lengyel.config.setup_impurities(seed_impurity_species, seed_impurity_weights)

# We store all of the input parameters in an xarray Dataset.
ds = xr.Dataset(data_vars=dict(
    seed_impurity_weights                       = seed_impurity_weights,
    seed_impurity_species                       = seed_impurity_species,
    # Declare other input parameters as pint Quantity objects with units.
    separatrix_electron_density                 = Quantity(3.3e19, ureg.m**-3),
    power_crossing_separatrix                   = Quantity(5.5, ureg.MW),
    fraction_of_P_SOL_to_divertor               = 2/3,
    target_electron_temp                        = Quantity(2.0, ureg.eV),
    heat_flux_broadening_factor                  = 3.0,
    plasma_current                              = Quantity(1.0, ureg.MA),
    magnetic_field_on_axis                      = Quantity(2.5, ureg.T),
    major_radius                                = Quantity(1.65, ureg.m),
    minor_radius                                = Quantity(0.5, ureg.m),
    average_ion_mass                            = Quantity(2.0, ureg.amu),
    sheath_heat_transmission_factor             = 8.0,
    parallel_connection_length                  = Quantity(20, ureg.m),
    divertor_parallel_length                    = Quantity(5.0, ureg.m),
    elongation_psi95                            = 1.6,
    triangularity_psi95                         = 0.3,
    ratio_of_upstream_to_average_poloidal_field = 4/3,
    target_angle_of_incidence                   = Quantity(3.0, ureg.degree)
))

# The CompositeAlgorithm determines the minimum set of input arguments. The call to .validate_inputs makes sure
# you have the necessary inputs in the Dataset. If you've declared a variable which isn't used by the algorithm,
# you'll get a warning.
algorithm.validate_inputs(ds)

# We run the algorithm and update the dataset, which now stores both the inputs and outputs.
ds = algorithm.update_dataset(ds)

# Finally, we can interact with the dataset to see the outputs. The model solves by fixed-point iteration and
# returns NaN for every output if it did not converge, so check the `converged` flag.
assert ds["converged"].item()

for species in ds["seed_impurity_species"]:
    cz = (ds["seed_impurity_concentration"] * ds["seed_impurity_weights"]).sel(dim_species=species).item()
    print(f"{species.item()} concentration: {cz:.2}")
```

The same calculation can be run from the command line. `input.yml` lists the `algorithms` to run and the `input` values, and any other plugins under `plugins`. `xlengyel` always registers `extended_lengyel` itself:

```bash
poetry run xlengyel input.yml output.yml
```

## Running the model forwards

The example above is an *inverse* solve: you give it the target electron temperature you want, and it tells you the impurity concentration needed to reach it. `run_forward_extended_lengyel_model` runs the same model in the opposite direction — you give it the impurity concentration, and it iterates to find the resulting target electron temperature.

The forward solve uses the same algorithm list with the model name swapped. The fixed-point iteration does not always converge, and **a non-converged solve returns `NaN` for every physics output** with the reason in `solver_status`, so always check the `converged` flag. `solver_status` is a `SolverStatus` integer (`CONVERGED` 0, `UNPHYSICAL` 1, `NO_ROOT` 2, `DIVERGED` 3, `ITERATION_CAP` 4) and `solver_iterations` the loop count; both are registered outputs of every model, as is `separatrix_electron_temp` (after `separatrix_z_effective`). Pass `raise_on_failure=True` to get a `SolverFailure` (carrying `.status`) instead of `NaN`.

```python
import cfspopcon
import extended_lengyel
import xarray as xr
from cfspopcon.unit_handling import Quantity, ureg

cfspopcon.register_plugin("extended_lengyel")
algorithm = cfspopcon.CompositeAlgorithm.from_list([
    "set_radas_dir",
    "read_atomic_data",
    "build_seed_impurity_radiation_integral",
    "build_seed_impurity_mean_charge",
    "run_forward_extended_lengyel_model",
])

seed_impurity_species, seed_impurity_weights = extended_lengyel.config.setup_impurities(["Nitrogen", "Argon"], [1.0, 0.05])

ds = xr.Dataset(data_vars=dict(
    seed_impurity_weights                       = seed_impurity_weights,
    seed_impurity_species                       = seed_impurity_species,
    # The impurity concentration is now an input, instead of the target electron temperature.
    seed_impurity_concentration                 = Quantity(3.8, ureg.percent),
    separatrix_electron_density                 = Quantity(3.3e19, ureg.m**-3),
    power_crossing_separatrix                   = Quantity(5.5, ureg.MW),
    fraction_of_P_SOL_to_divertor               = 2/3,
    heat_flux_broadening_factor                  = 3.0,
    plasma_current                              = Quantity(1.0, ureg.MA),
    magnetic_field_on_axis                      = Quantity(2.5, ureg.T),
    major_radius                                = Quantity(1.65, ureg.m),
    minor_radius                                = Quantity(0.5, ureg.m),
    parallel_connection_length                  = Quantity(20, ureg.m),
    divertor_parallel_length                    = Quantity(5.0, ureg.m),
    elongation_psi95                            = 1.6,
    triangularity_psi95                         = 0.3,
    target_angle_of_incidence                   = Quantity(3.0, ureg.degree),
))

algorithm.validate_inputs(ds)
ds = algorithm.update_dataset(ds)

if ds["converged"].item():
    print(f"Target electron temperature: {ds['target_electron_temp'].item():.2f}")
    print(f"Divertor neutral pressure: {ds['target_neutral_pressure'].item().to(ureg.Pa):.2f}")
else:
    print("The forward solve did not converge: its outputs are NaN.")
```

The model evaluates the heat conductivity separately in the divertor (divertor Z_eff) and the main chamber (upstream Z_eff). Optional inputs extend it, and change nothing at their defaults:

* `divertor_enrichment_factor`: the divertor impurity concentration divided by the upstream one.
* `toroidal_flux_expansion` and `flux_expansion_upstream_to_xpoint`: the upstream field strength relative to the target (B_u/B_t = R_t/R_u, as in cfspopcon) and to the X-point (B_u/B_xpt), including the Moulton flux-expansion term.
* `pressure_broadening_factor`: the static-pressure step across the X-point.
* `assume_point_heat_source_for_divertor` and `assume_point_heat_source_for_main_chamber`: `True` (default) has the heat entering a conduction leg at its upstream end (conduction prefactor 7/2); `False` has it entering uniformly along the leg (7/4).
* `fraction_of_power_in_first_lambda_q`: the share of the divertor power carried in the first lambda_q, 1 - 1/e by default.
* `target_ion_adiabatic_index`: the ion adiabatic index in the target sound speed, 1 by default.

`run_forward_extended_lengyel_model_with_fixed_neutral_pressure` and `run_inverse_extended_lengyel_model_with_fixed_neutral_pressure` are the same two directions with `target_neutral_pressure` given and the separatrix density unknown.

If its loop fails, the inverse model falls back to a bracketed solve of the steady-state power balance. `UNPHYSICAL` is a converged solve that needs a negative impurity concentration; `NO_ROOT` means the bracketed search found no steady state.

The forward model can have several steady states for one impurity concentration. `root_branch` picks the one that `run_forward_extended_lengyel_model` returns:

* `"coldest"` (default): the coldest one that the loop converges to. A scan of the power balance finds it, which makes a solve several times slower than `"hot"`. If the scan cannot resolve a root, the model falls back to `"hot"`.
* `"hot"`: the one that the Anderson-accelerated loop reaches from its default start, which is the hot state where several exist. Use it to recover the input of an inverse solve at a hot target.

`use_anderson_acceleration=False` runs the plain fixed-point loop alone, with no root scan, so `root_branch` has no effect.

`run_forward_extended_lengyel_model_all_roots` takes the same inputs and returns every root, coldest first, along a `root_branch` dimension of length 4, plus the true number of roots as `root_count`. Unused slots are `NaN` with `converged` False and status `NO_ROOT`. Roots alternate in stability, coldest first, and an unstable root is still reported as converged. The scan covers 0.01-2000 eV and does not resolve a pair of roots closer than its spacing, between 1% and 28% of the temperature.

`xlengyel-plot-bifurcation input.yml roots.png` plots every root against separatrix density at fixed power for a case file, with stability and the seeding each needs:

![Hot, cold and unstable target-temperature roots for input.yml](.github/steady_state_roots.png)

The forward and inverse models are consistent with each other when the forward solve uses `root_branch="hot"`: feeding the impurity concentration from one into the other recovers the original input, so long as both solves converge.

## Contributing

The extended Lengyel model is a research project, and there's plenty of room to extend the model with additional features. If you'd like to contribute to the project, contact the authors via the email in the paper or open a pull request. If you encounter any issues, bugs or mistakes, open an issue.
