# Seed and fixed impurities in the Lengyel power balance

This derivation gives the extended Lengyel power balance for a mix of impurity species of two kinds:

- **seed** impurities, whose concentrations scale together with one unknown $f_{seed}$ (the seeding level that the inverse model solves for), and
- **fixed** (background) impurities, whose concentrations are given.

It also covers the region-dependent factors that the solver applies to the power balance: pressure broadening $b_{p}$, divertor enrichment $f_{enrich}$, the $Z_{eff}$-reduced conductivity and the flux-expansion term $t_B$. It generalizes equations 33, 40 and 43 of Body, Kallenbach and Eich, NF 2025.

The result is used by `_inverse_step` and `_forward_step` in `iterative_solver/solver.py`. The radiation integrals come from `RadiationIntegralInterpolator` in `atomic_data/interpolators.py`.

## The Lengyel integral for one species

Let $x$ run along the field line from the target towards upstream, and let $q$ be the parallel heat flux towards the target. All heat is carried by Spitzer–Härm electron conduction,

$$
\frac{dT_e}{dx} = \frac{q}{(\kappa_{e0}/\kappa_z)\, T_e^{5/2}},
$$

where $\kappa_{e0}$ is the impurity-free coefficient and $\kappa_z(Z_{eff}) \geq 1$ is the correction of Brown and Goldston (NME 2021, eq. 10). For one impurity species with concentration $c_z = n_z/n_e$ and cooling curve $L_z(T_e)$, and a static pressure $n_e T_e = p_0$ that is constant along the integration,

$$
B\frac{d}{dx}\left(\frac{q}{B}\right) = n_e^2 c_z L_z(T_e).
$$

Expanding the left-hand side gives $dq/dx = n_e^2 c_z L_z + (q/B)\, dB/dx$. Multiply by $q$, substitute $q = (\kappa_{e0}/\kappa_z) T_e^{5/2}\, dT_e/dx$ into the radiation term and use $n_e^2 = p_0^2/T_e^2$:

$$
q\frac{dq}{dx} = \frac{\kappa_{e0}}{\kappa_z} p_0^2\, c_z L_z(T_e) \sqrt{T_e}\, \frac{dT_e}{dx} + \frac{q^2}{B}\frac{dB}{dx}.
$$

Integrating from point $a$ to point $b$ (with $T_a < T_b$) gives

$$
q_b^2 - q_a^2 = 2\frac{\kappa_{e0}}{\kappa_z} p_0^2\, c_z L_{INT,z}^{a \to b} - 2 t_B^{a \to b},
\qquad
L_{INT,z}^{a \to b} = \int_{T_a}^{T_b} L_z(T_e) \sqrt{T_e}\, dT_e,
\qquad
t_B^{a \to b} = -\int_a^b \frac{q^2}{B}\, dB .
$$

$t_B$ is the flux-expansion term of Moulton et al. (NF 2021) and is zero when $B$ is constant. Its closed form in the solver is derived in [flux_expansion.md](flux_expansion.md).

## Several species

Radiation from each species adds, so $c_z L_{INT,z}$ becomes a sum over species. Each seed concentration is written as $c_z = f_{seed}\, c_{rel,z}$, where the relative concentrations $c_{rel,z}$ are given (their normalization is arbitrary, since rescaling them only rescales $f_{seed}$). Then

$$
\sum_z c_z L_{INT,z}^{a \to b} = f_{seed}\, \Lambda_s^{a \to b} + \Lambda_f^{a \to b},
\qquad
\Lambda_s^{a \to b} = \sum_{z \in \mathrm{seed}} c_{rel,z} L_{INT,z}^{a \to b},
\qquad
\Lambda_f^{a \to b} = \sum_{z \in \mathrm{fixed}} c_z L_{INT,z}^{a \to b}.
$$

$\Lambda_s$ does not depend on $f_{seed}$, and $\Lambda_f$ is fully known. `RadiationIntegralInterpolator` returns each of them, with $c_{rel,z}$ or $c_z$ as its weights.

## The two legs

The conduction region is split at the divertor entrance (the X-point) into two legs, with $T_{e,cc} < T_{e,xpt} < T_{e,u}$:

- the **divertor leg**, from the entrance of the neutral-interaction region (cc) to the divertor entrance (div), and
- the **main-chamber leg**, from the divertor entrance to the outboard midplane (u).

Three factors differ between the legs:

- **Heat-flux broadening** $b_q$. The heat-flux width broadens by $b_q$ at the divertor entrance, so the flux on the divertor side is $q_{div}/b_q$, where $q_{div}$ is the flux on the main-chamber side.
- **Pressure broadening** $b_{p}$. The static pressure is $n_{e,u} T_{e,u}$ in the main chamber and $n_{e,u} T_{e,u} / b_{p}$ in the divertor leg, so $p_0^2$ in the divertor leg is $n_{e,u}^2 T_{e,u}^2 / b_{p}^2$. The same factor makes $1 - f_{mom-loss,SOL} = (1 - f_{mom-loss,c})/b_p$.
- **Enrichment** $f_{enrich}$. Every concentration (seed and fixed) is $c_z$ in the divertor and $c_z / f_{enrich}$ in the main chamber. The conductivity correction is evaluated per region: $\kappa_{z,div}$ from $Z_{eff,div}$ with the full $c_z$, and $\kappa_{z,u}$ from $Z_{eff,u}$ with $c_z/f_{enrich}$. $Z_{eff,u}$ also sets the upstream collisionality $\alpha_t$.

The two legs therefore give

$$
\left(\frac{q_{div}}{b_q}\right)^2 - q_{cc}^2 = 2\frac{\kappa_{e0}}{\kappa_{z,div}} \frac{n_{e,u}^2 T_{e,u}^2}{b_p^2} \left(f_{seed}\, \Lambda_s^{cc \to div} + \Lambda_f^{cc \to div}\right) - 2 t_B^{cc \to div},
$$
$$
q_u^2 - q_{div}^2 = 2\frac{\kappa_{e0}}{\kappa_{z,u}} n_{e,u}^2 T_{e,u}^2\, \frac{f_{seed}\, \Lambda_s^{div \to u} + \Lambda_f^{div \to u}}{f_{enrich}} - 2 t_B^{div \to u}.
$$

These are two equations, linear in $f_{seed}$ and $q_{div}^2$.

## Combining the legs

Multiplying the divertor-leg equation by $b_q^2$ and adding the main-chamber equation eliminates $q_{div}$:

$$
q_u^2 - b_q^2 q_{cc}^2 + 2 t_B^{tot} = 2\kappa_{e0} n_{e,u}^2 T_{e,u}^2 \left(f_{seed}\, D_s + D_f\right),
\qquad
t_B^{tot} = b_q^2\, t_B^{cc \to div} + t_B^{div \to u},
$$

with the leg-weighted integrals

$$
D_s = \frac{b_q^2}{b_p^2} \frac{\Lambda_s^{cc \to div}}{\kappa_{z,div}} + \frac{\Lambda_s^{div \to u}}{f_{enrich}\, \kappa_{z,u}},
\qquad
D_f = \frac{b_q^2}{b_p^2} \frac{\Lambda_f^{cc \to div}}{\kappa_{z,div}} + \frac{\Lambda_f^{div \to u}}{f_{enrich}\, \kappa_{z,u}} .
$$

**Inverse model** (target temperature given, so $q_{cc}$ is known):

$$
f_{seed} = \frac{q_u^2 - b_q^2 q_{cc}^2 + 2 t_B^{tot}}{2\kappa_{e0} n_{e,u}^2 T_{e,u}^2\, D_s} - \frac{D_f}{D_s} .
$$

The fixed impurities radiate part of the power, so they reduce the seeding needed by $D_f/D_s$. A negative $f_{seed}$ means the fixed impurities alone already radiate more than required. With no seed impurities ($D_s = 0$) there is nothing to solve for. With one seed species, no fixed species, $b_p = f_{enrich} = 1$, $\kappa_{z,div} = \kappa_{z,u}$ and $t_B = 0$, this is the original extended Lengyel result.

**Forward model** (all concentrations given):

$$
q_{cc}^2 = \frac{q_u^2 + 2 t_B^{tot} - 2\kappa_{e0} n_{e,u}^2 T_{e,u}^2 \left(f_{seed}\, D_s + D_f\right)}{b_q^2} .
$$

## Heat flux at the divertor entrance

Once $f_{seed}$ is known, the main-chamber equation with $t_B$ left out gives the upstream-referenced divertor-entrance flux

$$
\tilde q_{div}^2 = q_u^2 - 2\frac{\kappa_{e0}}{\kappa_{z,u}} n_{e,u}^2 T_{e,u}^2\, \frac{f_{seed}\, \Lambda_s^{div \to u} + \Lambda_f^{div \to u}}{f_{enrich}} .
$$

The solver uses it for the X-point flux in $t_B$ (with $f_{seed}$ from the previous iteration in the inverse model).

## Names in the code

| Here | Code |
| --- | --- |
| $f_{seed}$ | `seed_impurity_concentration` |
| $\Lambda_s^{cc \to div}$, $\Lambda_s^{div \to u}$, $\Lambda_f^{cc \to div}$, $\Lambda_f^{div \to u}$ | `L.Ls_cc_div`, `L.Ls_div_u`, `L.Lf_cc_div`, `L.Lf_div_u` |
| $2 n_{e,u}^2 T_{e,u}^2$ | `k_base` |
| $\kappa_{e0}/\kappa_{z,div}$, $\kappa_{e0}/\kappa_{z,u}$ | `divertor_heat_conductivity_factor`, `upstream_heat_conductivity_factor` |
| $\kappa_{e0} D_s$, $\kappa_{e0} D_f$ | `D_seed`, `D_fixed` |
| $b_q$, $b_p$, $f_{enrich}$ | `heat_flux_broadening_factor`, `pressure_broadening_factor`, `divertor_enrichment_factor` |
| $t_B^{tot}$ | `calc_tB` |
