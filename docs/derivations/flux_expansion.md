# Flux expansion in the extended Lengyel model

These derivations back the magnetic-flux-expansion treatment of the iterative solver
(`extended_lengyel.iterative_solver`). The starting point is Moulton et al. 2021, NF 61 046029. The code points here from
`physics.heat_entry_profile`, `physics.HeatEntryVariables`, `physics.calc_temperature_at_xlgl_points`,
`physics.calc_tB` and `spatial_lengyel_model`.

Notation: `B_u`, `B_xpt` and `B_t` are the field strengths upstream, at the X-point and at the
target (the cc interface sits at the target field, since the convection layer is only a few mm
wide). The inputs are the ratios `toroidal_flux_expansion = B_u / B_t` (= `R_t / R_u`) and
`flux_expansion_upstream_to_xpoint = B_u / B_xpt`. The divertor leg runs cc to X-point
(`cc -> div`), the main-chamber leg runs X-point to upstream (`div -> u`). `b_q` is the heat-flux
broadening, `f_enrich` the divertor enrichment.

## The spatial Lengyel reference

`spatial_lengyel_model/spatial_lengyel_integration.py` integrates the 1D parallel power balance along the field line,
from the convection-conduction (cc) interface near the target up to the upstream point. Unlike
the reduced model (`solver.py`), which evaluates the radiation as a temperature integral under a
constant-field assumption, it integrates the conservative field-line energy equation

    B d/ds (q_parallel / B) = P_radiation                       (Moulton et al. 2021 eq 1)

with `scipy.integrate.solve_ivp`. Written out, `dq_parallel/ds = P_radiation + q_parallel (1/B) dB/ds`.
The second term is the flux-expansion correction, whose integral is the
`t_B = - integral (q_parallel**2 / B) dB` term of Moulton et al. 2021 (eqs 10-11). The reference
captures it exactly, so it is the ground truth for the reduced model's closed-form `t_B`.

`integrate_spatial_lengyel` takes any cooling curve `L(n_e, T_e)`. `run_spatial_lengyel_model` takes it from the 2D radas/ADAS data;
`radiation_integral_radiated_power_coefficient` builds it from the reduced model's `RadiationIntegralInterpolator` splines. The pointwise cooling curve `sum_z w_z L_z(T)` is the temperature derivative of the
radiation integral `L_INT` (which integrates `sum_z w_z L_z(T) sqrt(T)`), so with that coefficient both models share
their atomic physics exactly and the comparison isolates the flux-expansion treatment.

The field strength varies linearly in the parallel coordinate (a constant gradient `dB/ds` within
each leg), running `B_t -> B_xpt -> B_u`. Only the ratios enter, because the absolute scale cancels
in `(1/B) dB/ds`; a globally constant gradient is the special case where `B_xpt` is the linear
interpolant of `B_t` and `B_u`. The exact per-leg `t_B` is accumulated as an ODE state, so it is
reported without further approximation.

## Leg-mean field factors in the conduction ladder

The conductive flux is anchored upstream and `q_parallel / B` is conserved along each leg, so
`q(s) = q_||u B(s) / B_u`. The flux that enters the conduction integral of a leg is therefore
`q_||u` times the leg mean of `B / B_u`. For `B` linear in `s` that mean is the average of the
leg's endpoint ratios:

- divertor leg: `0.5 (B_t / B_u + B_xpt / B_u)`
- main-chamber leg: `0.5 (B_xpt / B_u + 1)`

Both are 1 at the default ratios. With uniform heat entry and flux expansion, the product of this
factor with the uniform-entry prefactor below is approximate.

## Heat entry: the 7/2 and 7/4 prefactors

Integrating the conduction equation `q = kappa T^(5/2) dT/ds` over a leg of length `L` gives
`T_b^(7/2) = T_a^(7/2) + (7/2) integral q ds / kappa`.

- Point source (`assume_point_heat_source_* = True`): `q` is constant along the leg, so the
  integral is `q L` and the prefactor is 7/2.
- Uniform entry (`False`): power enters uniformly per unit length, so `q` falls linearly to zero
  at the leg's upstream end. The integral is `q L / 2` and the prefactor is 7/4. This is exact
  only in a uniform field.

## Uniform-entry weight of t_B

With uniform entry, `q/B` (the power in the flux tube) falls linearly to zero along the leg. Write
`q/B = (q/B)_full (1 - x)` for `x` from 0 to 1 along the leg, with `B = B_full + (B_zero - B_full) x`
linear in `s`, where `B_full` is the field where `q/B` is full and `B_zero` where it reaches zero.
Then

    integral (q/B)^2 B dB = (q/B)_full^2 (B_zero - B_full) (B_full / 3 + (B_zero - B_full) / 12)

while a point source (constant `q/B`) gives `(q/B)_full^2 (B_zero^2 - B_full^2) / 2`. Their ratio
is the weight that `HeatEntryVariables.mean_square_flux_weight` returns:

    (3 B_full + B_zero) / (6 (B_full + B_zero))

which is 1/3 in a uniform field. `calc_tB` applies it per leg with `q/B` full at the target-side
end (`B_t` below the X-point, `B_xpt` above it). It is exact without radiation and approximate
with it, which is why uniform entry on a leg whose field varies emits `UniformHeatEntryWarning`.

## Closed-form t_B in the reduced model

The field strength varies along the field line, so the conserved conductive quantity is
`q_parallel / B` rather than `q_parallel`. Integrating the conservative energy equation introduces
`t_B = - integral (q_parallel**2 / B) dB`, which is zero when `B` is constant. The upstream power
balance combines the two legs as `q_||u^2 - b_q^2 q_cc^2 + 2 t_B`, with the combined correction
`t_B = b_q^2 t_B^{cc->div} + t_B^{div->u}` (the divertor leg carries the same `b_q^2` as its
radiation integral; see [mixed_impurities.md](mixed_impurities.md) for the full balance).

`t_B` is evaluated in the upstream-referenced flux `q_up = q_parallel B_u / B` (the manuscript's
`q~`), which removes the
flux expansion, so `q_up = q_||u` everywhere in the no-radiation limit. That gives

    t_B^{a->b} = - <q_up^2> (B_b^2 - B_a^2) / (2 B_u^2)

where angle brackets are the along-leg average, with only radiation varying `q_up` along the field
line. The assumptions are:

- **Radiation reduces the flux.** The X-point value follows from the main-chamber radiation,
  `q_xpt^2 = q_||u^2 - k_base (kappa_e0 / heat_conductivity_reduction_factor)_u L_INT^{div->u} / f_enrich`,
  which is the upstream balance with `t_B` itself neglected (a correction to a correction).
- **Per-leg representative flux.** The main-chamber leg, where radiation is weak at high
  temperature, uses the mean of its squared endpoints, `0.5 (q_xpt^2 + q_||u^2)`. On the divertor
  leg radiation peaks near the target, so `q_up` stays near its X-point value `q_xpt / b_q` over
  most of the leg, and the leg uses `q_xpt^2`.
- **Reference field `B_u`, not the local `B_xpt`.** Both legs divide by `B_u`, consistently with
  how `q_xpt` is defined from the flux-expansion-free balance above. Referencing the divertor leg
  to the local `B_xpt` would double-count the flux expansion and break the no-radiation limit.

This is exact in the no-radiation limit (`q_xpt -> q_||u` gives `0.5 q_||u^2 ((B_t / B_u)^2 - 1)`)
and is checked against the spatial Lengyel reference by
`test_flux_expansion_matches_the_spatial_reference`. With up to 4% nitrogen the error in `t_B` is below
2% for `b_q = 3` up to `B_t / B_u = 2`; for `b_q = 1` it grows with the field ratio and the radiation,
reaching about 3% at `B_t / B_u = 1.5` and 10% at 2.

`t_B` uses the radiation-reduced flux, whereas the conduction ladder uses the radiation-free
`q_||u`, so the two are not strictly consistent. This is accepted because the conduction integral
depends only weakly on `q_parallel` (through the 7/2 power) while `t_B` is quadratic in it. A
temperature-integral treatment, or reducing `q_parallel` for radiation in the ladder as well, would
remove both the residual and the inconsistency.
