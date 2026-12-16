# Changelog

## 2.0.0 (unreleased)

Breaking: v2 is a cfspopcon 9 plugin with a single iterative solver. Names follow cfspopcon, and results differ from 1.x. The script `utilities/upgrade_v1_config/upgrade_v1_config.py` ports a 1.x case file.

### Model

One extended Lengyel model, `extended_lengyel.iterative_solver`, replaces the modular `Lengyel_model_*` variants. Its algorithms share one fixed-point loop, which runs to convergence instead of for a fixed number of iterations:

- `run_inverse_extended_lengyel_model`: target temperature in, impurity concentration out. It replaces `run_extended_lengyel_model_with_S_Zeff_and_alphat_correction`.
- `run_forward_extended_lengyel_model`: impurity concentration in, target temperature out.
- `run_forward_extended_lengyel_model_all_roots`: every forward steady state, up to 4, along a `root_branch` dimension, with `root_count`.
- `run_inverse_extended_lengyel_model_with_fixed_neutral_pressure` and `run_forward_extended_lengyel_model_with_fixed_neutral_pressure`: the same two directions, with the divertor neutral pressure given and the separatrix density solved for.

Results differ from 1.x because:

- the heat conductivity is evaluated separately in the divertor and the main chamber;
- `alpha_t` uses the simplified SepOS form, 3.1e-18 sqrt(2/A) R q_cyl^2 n Z_eff / T^2, instead of Eich 2020 eq 9;
- the target sound speed follows Stangeby 2018 eq 23, with the target T_i/T_e and n_e/n_i, instead of sqrt(2 T_e / m).

New optional inputs, which change nothing at their defaults:

- `divertor_enrichment_factor`: divertor impurity concentration over upstream concentration.
- `toroidal_flux_expansion` and `flux_expansion_upstream_to_xpoint`: flux expansion along the field line (derivation in `docs/derivations/flux_expansion.md`).
- `pressure_broadening_factor`: the static-pressure step across the X-point.
- `assume_point_heat_source_for_divertor` and `assume_point_heat_source_for_main_chamber` (default `True`, conduction prefactor 7/2): `False` gives uniform heat entry along that leg (7/4). They replace the `conduction_prefactor_in_*` inputs. `UniformHeatEntryWarning` is raised when uniform entry meets a varying field, where the flux-expansion factor is approximate.
- `fraction_of_power_in_first_lambda_q` (default 1 - 1/e).
- `target_ion_adiabatic_index` (default 1).

### Solver

- Every model returns `separatrix_electron_temp`, `solver_status`, `solver_iterations` and `converged`. `solver_status` is a `SolverStatus`: `CONVERGED`, `UNPHYSICAL`, `NO_ROOT`, `DIVERGED` or `ITERATION_CAP`.
- A failed solve returns NaN for every physics output, so mask on `converged`. `raise_on_failure=True` raises `SolverFailure` instead.
- The forward model can have several steady states. It returns the coldest stable one by default (`root_branch="coldest"`); `root_branch="hot"` returns the one that the Anderson-accelerated loop reaches.
- When its loop fails, the inverse model falls back to a bracketed solve of the power balance.
- `use_anderson_acceleration=False` runs the plain fixed-point loop alone in `run_forward_extended_lengyel_model`, without the root scan.
- `xlengyel-plot-bifurcation input.yml roots.png` plots every forward root against separatrix density.

### Names

- Inputs, outputs and algorithms take cfspopcon's names, with no aliases. `cc` names the conduction-convection interface and the convection layer. `utilities/upgrade_v1_config/v1_to_v2_names.yaml` is the full table.
- `utilities/upgrade_v1_config/upgrade_v1_config.py V1_FILE V2_FILE` applies that table to a 1.x case file. It converts bare numbers whose default unit changed, refuses algorithms that 2.0 does not have, lists the inputs that are not set, and drops comments.

### Packaging

- Importing `extended_lengyel` registers nothing. Call `cfspopcon.register_plugin("extended_lengyel")`, or list it under `plugins` in an input file. `xlengyel` always registers it.
- Algorithms are found with `cfspopcon.registry["name"]`. Default units are in `variables.yaml`, which replaces `extended_units.yaml`.
- The source is in `src/extended_lengyel`. Modules moved:
  - `adas_data` -> `atomic_data.adas`
  - `mavrin_data` -> `atomic_data.mavrin`
  - `extended_lengyel_model.Lengyel_model_core` -> `atomic_data.interpolators`
  - `extended_lengyel_model.convective_loss_fits` -> `cc_fits`
  - `config.promote_to_coordinate` -> `xr_helpers.promote_to_coordinate`
- `radas_config.yml` is removed: `poetry run radas` uses the default config shipped with radas.

### Configuration and fits

- `read_config` warns about keys that the selected algorithm does not use. Pass `warn_if_unused=False` for a config shared between algorithms.
- `xlengyel-fit-convective-layer` regenerates the convection-layer fit in `curve_fit.yml`, which no longer stores `*_uncertainty` entries.

### Fixed

- `read_config` removes only the `PATH:` prefix. It also stripped any leading `P`, `A`, `T`, `H` or `:` from the path itself.
- `run_kallenbach_model_to_cc` reports failure when the conduction-dominated interface is never reached. It reported success with the interface at the divertor end.
- `kallenbach_idl_translation` gives the target point the same hydrogen radiation form as the rest of the profile. It was 0 there.

### Removed

- The modular model: `basic_lengyel_model`, the `extended_lengyel_model_with_S*` family, their `run_*` algorithms, `extended_lengyel_for_experiment_inputs`, and the steps only they used (`calc_required_power_loss_fraction`, `calc_parallel_heat_flux_at_target_from_power_loss_fraction`, `calc_separatrix_electron_temp_no_broadening`, `calc_separatrix_electron_temp_with_broadening`, `calc_separatrix_total_pressure_LG`). Use 1.x to reproduce the published step-by-step variants.
- Algorithms that the models now cover or that nothing calls: `calc_Goldston_kappa_z`, `calc_Kallenbach_kappa_z`, `ignore_kappa_z`, `ignore_power_loss_in_convection_layer`, `ignore_temp_ratio_in_convection_layer`, `ignore_density_ratio_in_convection_layer`, `calc_target_electron_temp_from_cc_fit`, `calc_heat_flux_perp_to_target`, `calc_lambda_int_from_lambda_q`, `calc_lambda_q_HD`, `calc_qdet_ext_7a`, `calc_qdet_ext_7b`, `calc_radiative_efficiency`, `compare_alphat_lengyel_model_to_kallenbach_scaling` and `set_single_impurity_species`.
- `directories.output_dir`: importing the package no longer creates an `output` folder.

### Notebooks

- `1.Developing_the_model.ipynb` and `2.Checking_the_model.ipynb` replace the eight analysis notebooks, and use the shipped model.
