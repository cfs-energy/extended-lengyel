"""Speed up the fixed-point iteration by mixing the last few physics updates.

Each iteration takes the current state (temperatures, impurity fraction, Z_eff)
and the physics returns the state those values imply. A steady state is where
the returned state equals the one that was supplied. Taking the returned state
in full can oscillate: the inverse loop at a hot target temperature often
bounces between two values and never settles. Taking a fixed fraction of the
step (under-relaxation) stops the bounce, but then the loop needs many iterations.

Anderson acceleration keeps the last few steps and asks which combination of them
would have made the mismatch, returned state minus supplied state, as small as
possible. The next state is that combination. When the recent steps were bouncing,
the combination lands between them and the oscillation dies. When they were
already marching toward the answer, the combination takes a longer step and the
loop finishes sooner. If the history is too short, or a value is not finite, the
plain physics update is used unchanged.

Two forms, because the two loops iterate different quantities:

- ``anderson_step`` mixes the forward state (temperatures, alpha_t, Z_eff). Those
  quantities have to stay positive, so the mix is done on their logarithms: a
  step is then a fractional change, and the result cannot go negative.
- ``anderson_step_linear`` mixes the inverse state. The impurity fraction is
  allowed to go negative while the loop is still searching, so the mix is done
  on the numbers themselves. Each component is divided by a scale first, so a
  temperature in eV does not drown out a concentration of a few percent.
"""

import numpy as np

# Past updates kept for the fit. Three is enough to cancel a 2-cycle, and the
# fit stays small beside a state of about five components. A choice of this
# solver, not a value from a reference.
ANDERSON_DEPTH = 3
# Largest |log(accelerated) - log(plain update)|. 1.1 is about a factor of
# three: a bad fit cannot jump further than that from the unaccelerated step.
ANDERSON_MAX_LOG_STEP = 1.1

# Fixed-neutral-pressure inverse loop: scales of (T_sep [eV], alpha_t, Z_eff,div, Z_eff,sep, c_z, n_sep [n20]) that make the
# Anderson residual columns comparable.
INVERSE_ANDERSON_SCALES_FNP = np.array([100.0, 1.0, 1.0, 1.0, 0.05, 0.1])


def anderson_step(history: list, current: np.ndarray, updated: np.ndarray) -> np.ndarray:
    """Accelerated next state for quantities that stay positive.

    ``current`` is this iteration's state and ``updated`` is the plain physics
    update. The return value is that update, shifted by the recent history so
    the loop stops oscillating. The plain update is returned unchanged when
    the history cannot be used.

    Args:
        history: recent ``(log current, log updated)`` pairs, edited in place.
        current: state at the start of this iteration.
        updated: state after one plain fixed-point update.
    """
    if not (np.all(np.isfinite(updated)) and np.all(updated > 0) and np.all(current > 0)):
        history.clear()
        return updated
    log_current, log_updated = np.log(current), np.log(updated)
    history.append((log_current, log_updated))
    del history[: -(ANDERSON_DEPTH + 1)]
    if len(history) < 2:
        return updated
    log_states = np.array([step[0] for step in history])
    # Fixed-point mismatch of each stored step, in log space.
    log_residuals = np.array([step[1] - step[0] for step in history])
    residual_changes = np.diff(log_residuals, axis=0).T
    state_changes = np.diff(log_states, axis=0).T
    # Weights that best cancel the recent mismatches, applied as a correction to the plain update.
    mixing = np.linalg.lstsq(residual_changes, log_residuals[-1], rcond=1e-10)[0]
    log_next = np.clip(
        log_updated - (state_changes + residual_changes) @ mixing,
        log_updated - ANDERSON_MAX_LOG_STEP,
        log_updated + ANDERSON_MAX_LOG_STEP,
    )
    if not np.all(np.isfinite(log_next)):
        history.clear()
        return updated
    return np.exp(log_next)


def anderson_step_linear(history: list, current: np.ndarray, updated: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Accelerated next state for the inverse loop, where the impurity fraction may be negative.

    Same role as ``anderson_step``, in ordinary numbers rather than logarithms.
    ``scales`` puts temperature, alpha_t, Z_eff, concentration, and (when it is
    iterated) density on a comparable footing before the mix.

    Args:
        history: recent scaled ``(current, updated)`` pairs, edited in place.
        current: state at the start of this iteration.
        updated: state after one plain fixed-point update.
        scales: one positive scale per component of the state.
    """
    if not (np.all(np.isfinite(updated)) and np.all(np.isfinite(current))):
        history.clear()
        return updated
    scaled_current, scaled_updated = current / scales, updated / scales
    history.append((scaled_current, scaled_updated))
    del history[: -(ANDERSON_DEPTH + 1)]
    if len(history) < 2:
        return updated
    scaled_states = np.array([step[0] for step in history])
    residuals = np.array([step[1] - step[0] for step in history])
    residual_changes = np.diff(residuals, axis=0).T
    state_changes = np.diff(scaled_states, axis=0).T
    # Weights that best cancel the recent mismatches, applied as a correction to the plain update.
    mixing = np.linalg.lstsq(residual_changes, residuals[-1], rcond=1e-10)[0]
    scaled_next = scaled_updated - (state_changes + residual_changes) @ mixing
    if not np.all(np.isfinite(scaled_next)):
        history.clear()
        return updated
    return scaled_next * scales
