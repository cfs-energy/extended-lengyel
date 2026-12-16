"""Bracketed steady-state solves of the power balance, used where the fixed-point iteration fails or is blind.

At a fixed point of the inverse loop every iterated quantity equals its own update, so for a given
impurity fraction ``c`` the temperatures (T_div, T_u) solve the conduction ladder with Z_eff and alpha_t
evaluated at that same state, and the power balance then returns the impurity fraction ``c_req(c)`` that
reaches the requested target temperature. The steady state is the root of ``c_req(c) - c``, found by
bracketing, which cannot diverge the way the loop does at hot target temperatures. The same balance, evaluated at a
trial target temperature and a known impurity fraction, gives the forward model's residual (see ``forward_roots``).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq, fsolve

from .constants import n20_to_m3
from .physics import (
    CCLossVariables,
    calc_alpha_t,
    calc_cc_interface_temp,
    calc_cc_losses,
    calc_flux_tube_geometry,
    calc_reduced_electron_heat_conductivity,
    calc_lambda_q,
    calc_lengyel_integrals,
    calc_q_parallel,
    calc_separatrix_total_pressure_from_upstream_state,
    calc_target_electron_temp_basic,
    calc_tB,
    calc_temperature_at_xlgl_points,
    calc_z_effective_at_temperature,
    calc_f_other,
)
from .status import SolverStatus

if TYPE_CHECKING:
    from .solver import ModelInputs

# Starting points (T_div, T_u in eV) for the inner ladder solve; the first that converges is used.
_LADDER_STARTS = ((60.0, 110.0), (20.0, 60.0), (150.0, 250.0))
# Bracket for c: a hot-side limit that widens by doubling, and a cold-side one that widens towards more negative c.
_C_LOW, _C_HIGH, _C_HIGH_MAX, _C_LOW_MIN = -0.01, 0.6, 4.8, -0.16


@dataclass(frozen=True)
class SteadyState:
    """Fixed point of the loop, used to warm-start it so the result is assembled by the loop itself.

    The forward-only fields are NaN for an inverse state.
    """

    seed_impurity_concentration: float
    separatrix_electron_temp: float
    alpha_t: float
    divertor_z_effective: float
    separatrix_z_effective: float
    target_electron_temp: float = np.nan
    divertor_entrance_electron_temp: float = np.nan
    q_parallel_at_cc_interface: float = np.nan


@dataclass(frozen=True)
class RequiredImpurityFraction:
    """One evaluation of the power balance: the impurity fraction it requires, and the temperatures it was evaluated at.

    ``PowerBalance`` is the balance as a function of the trial impurity fraction. This is a single value of that function.
    """

    required_c: float
    state: dict
    divertor_entrance_electron_temp: float
    separatrix_electron_temp: float
    q_parallel_at_cc_interface: float


class PowerBalance:
    """The power balance at a fixed target temperature, as a function of the trial impurity fraction.

    For each trial fraction the divertor-entrance and separatrix temperatures are solved, and the balance
    then says what fraction would actually be needed to reach the requested target temperature. A steady
    state is where that required fraction equals the trial fraction. ``RequiredImpurityFraction`` is one
    such evaluation; this class is the function that produces it.
    """

    def __init__(self, p: "ModelInputs", target_electron_temp: float, losses: CCLossVariables, electron_temp_at_cc_interface: float):
        """Fix the inputs, the target temperature and its convection-layer losses."""
        self.p = p
        self.target_electron_temp = target_electron_temp
        self.losses = losses
        self.electron_temp_at_cc_interface = electron_temp_at_cc_interface
        self.geo = calc_flux_tube_geometry(p)
        self.f_other = calc_f_other(p)

    @classmethod
    def at(cls, p: "ModelInputs", target_electron_temp: float) -> "PowerBalance":
        """Build the balance at ``target_electron_temp`` with its convection-layer losses and interface temperature."""
        losses = calc_cc_losses(target_electron_temp)
        return cls(p, target_electron_temp, losses, calc_cc_interface_temp(target_electron_temp, losses))

    def evaluate(self, c: float, t_div: float, t_u: float) -> dict:
        """Z_eff, alpha_t, q_parallel and the conduction factors at (c, T_div, T_u), and the ladder they imply."""
        p, geo = self.p, self.geo
        z_sep = calc_z_effective_at_temperature(c, t_u, p, enrichment_factor=p.divertor_enrichment_factor)
        z_div = calc_z_effective_at_temperature(c, t_div, p)
        alpha_t = calc_alpha_t(
            separatrix_electron_density=p.require("separatrix_electron_density") * n20_to_m3,
            separatrix_electron_temp=t_u,
            cylindrical_safety_factor=geo.cylindrical_safety_factor,
            major_radius=p.major_radius,
            average_ion_mass=p.average_ion_mass,
            z_effective=z_sep,
        )
        lambda_q = calc_lambda_q(t_u, alpha_t, geo, p, clamp_alpha_t=False)
        q_u = calc_q_parallel(lambda_q, geo, p)
        k_div = calc_reduced_electron_heat_conductivity(z_div)
        k_up = calc_reduced_electron_heat_conductivity(z_sep)
        new_div, new_u = calc_temperature_at_xlgl_points(self.electron_temp_at_cc_interface, q_u, k_div, k_up, p)
        return dict(new_div=new_div, new_u=new_u, z_sep=z_sep, z_div=z_div, alpha_t=alpha_t, q_u=q_u, k_div=k_div, k_up=k_up)

    def temperatures_at_xlgl_points(self, c: float) -> tuple[float, float] | None:
        """Self-consistent divertor-entrance and separatrix temperatures at impurity fraction ``c``."""

        def residual(x):
            t_div, t_u = np.exp(x)
            e = self.evaluate(c, t_div, t_u)
            return [np.log(e["new_div"]) - x[0], np.log(e["new_u"]) - x[1]]

        for start in _LADDER_STARTS:
            with np.errstate(all="ignore"):
                x, _, ier, _ = fsolve(residual, np.log(start), full_output=True, xtol=1e-13)
                ok = ier == 1 and np.max(np.abs(residual(x))) < 1e-10
            if ok:
                return tuple(np.exp(x))
        return None

    def required_c_or_raise(self, c: float) -> RequiredImpurityFraction:
        """``required_c``, for a ``c`` at which the balance is known to be defined."""
        required = self.required_c(c)
        if required is None:
            raise ValueError(f"the power balance has no solution at c={c}")
        return required

    def required_c(self, c: float) -> RequiredImpurityFraction | None:
        """The fraction the power balance requires with Z_eff and alpha_t evaluated at ``c``; None if undefined."""
        p, losses, n = self.p, self.losses, self.p.require("separatrix_electron_density")
        b_q, b_pres, f_enrich = p.heat_flux_broadening_factor, p.pressure_broadening_factor, p.divertor_enrichment_factor
        temps = self.temperatures_at_xlgl_points(c)
        if temps is None:
            return None
        t_div, t_u = temps
        e = self.evaluate(c, t_div, t_u)
        with np.errstate(all="ignore"):
            t_basic = calc_target_electron_temp_basic(e["q_u"], calc_separatrix_total_pressure_from_upstream_state(n, t_u, p), p)
            one_minus_f_pow_sol = np.sqrt(self.target_electron_temp / t_basic * ((1.0 - losses.momentum) / b_pres) ** 2 / self.f_other)
            qcc = e["q_u"] * one_minus_f_pow_sol / p.toroidal_flux_expansion / (1.0 - losses.power)
            L = calc_lengyel_integrals(self.electron_temp_at_cc_interface, t_div, t_u, p)
            k_base = 2.0 * n**2 * t_u**2
            lambda_seed = e["k_div"] * b_q**2 / b_pres**2 * L.Ls_cc_div + e["k_up"] * L.Ls_div_u / f_enrich
            lambda_fixed = e["k_div"] * b_q**2 / b_pres**2 * L.Lf_cc_div + e["k_up"] * L.Lf_div_u / f_enrich
            tB = calc_tB(
                e["q_u"],
                k_base,
                e["k_up"],
                c * L.Ls_div_u + L.Lf_div_u,
                f_enrich,
                p.toroidal_flux_expansion,
                p.flux_expansion_upstream_to_xpoint,
                assume_point_heat_source_for_divertor=p.assume_point_heat_source_for_divertor,
                assume_point_heat_source_for_main_chamber=p.assume_point_heat_source_for_main_chamber,
            )
            c_req = (e["q_u"] ** 2 - b_q**2 * qcc**2 + 2.0 * tB) / (k_base * lambda_seed) - lambda_fixed / lambda_seed
        return RequiredImpurityFraction(c_req, e, t_div, t_u, qcc) if np.isfinite(c_req) else None

    def residual(self, c: float) -> float:
        """``required_c(c) - c``, NaN where the balance is undefined."""
        r = self.required_c(c)
        return np.nan if r is None else r.required_c - c


def solve_inverse_steady_state(
    p: "ModelInputs", losses: CCLossVariables, electron_temp_at_cc_interface: float
) -> SteadyState | SolverStatus:
    """Root of c_req(c) - c for the inverse model, or the status explaining why there is none.

    ``UNPHYSICAL`` is returned for a negative root, or when the balance requires less than c on the whole bracket (the root is then at negative c); ``NO_ROOT`` when none lies in the bracket or the ladder is unsolvable.
    """
    balance = PowerBalance(p, p.require("target_electron_temp"), losses, electron_temp_at_cc_interface)
    residual_c = balance.residual

    # Bracket: pull an undefined end towards 0, and when the ends share a sign widen outward
    # (hot side by doubling c, cold side towards negative c, both limited).
    c_low, c_high = _C_LOW, _C_HIGH
    residual_low, residual_high = residual_c(c_low), residual_c(c_high)
    for _ in range(6):
        if np.isfinite(residual_low):
            break
        c_low *= 0.5
        residual_low = residual_c(c_low)
    for _ in range(8):
        if np.isfinite(residual_high):
            break
        c_high *= 0.5
        residual_high = residual_c(c_high)
    if not (np.isfinite(residual_low) and np.isfinite(residual_high)):
        return SolverStatus.NO_ROOT
    while residual_low * residual_high > 0:
        # Required c below c everywhere on the bracket: any root lies at negative c, which is UNPHYSICAL rather than absent.
        no_root = SolverStatus.UNPHYSICAL if residual_high < 0 else SolverStatus.NO_ROOT
        if residual_high > 0 and c_high < _C_HIGH_MAX:
            c_high *= 2.0
            residual_high = residual_c(c_high)
        elif residual_low < 0 and c_low > _C_LOW_MIN:
            c_low *= 2.0
            residual_low = residual_c(c_low)
        else:
            return no_root
        if not (np.isfinite(residual_low) and np.isfinite(residual_high)):
            return no_root

    try:
        c_root = brentq(residual_c, c_low, c_high, xtol=1e-14, rtol=1e-12)
    except ValueError:
        # brentq refuses an undefined (NaN) balance inside the bracket.
        return SolverStatus.NO_ROOT
    if c_root < 0.0:
        return SolverStatus.UNPHYSICAL
    at_root = balance.required_c_or_raise(c_root)
    e = at_root.state
    return SteadyState(c_root, at_root.separatrix_electron_temp, e["alpha_t"], e["z_div"], e["z_sep"])


def solve_inverse_steady_state_at_target(p: "ModelInputs") -> SteadyState | SolverStatus:
    """Solve the inverse steady state at ``p.target_electron_temp``, with the losses and interface temperature that target implies."""
    balance = PowerBalance.at(p, p.require("target_electron_temp"))
    return solve_inverse_steady_state(p, balance.losses, balance.electron_temp_at_cc_interface)
