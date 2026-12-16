"""Outcome codes of an extended Lengyel solve."""

from enum import IntEnum


class SolverStatus(IntEnum):
    """Why a solve did or did not return a solution; integer-valued so it can be a plain array output."""

    CONVERGED = 0
    UNPHYSICAL = 1  # converged, but to a negative impurity fraction / Z_eff < 1 (inverse), negative T_et or an unstable root (forward)
    NO_ROOT = 2  # a bracketed root search found no solution of the steady-state balance
    DIVERGED = 3  # the iteration produced NaN (e.g. negative Z_eff feeding a square root)
    ITERATION_CAP = 4  # maximum_iterations reached without meeting the tolerance


class SolverFailure(RuntimeError):
    """Raised instead of returning NaN when a solve is run with ``raise_on_failure=True``."""

    def __init__(self, status: SolverStatus):
        """Carry the failing status as ``.status``."""
        super().__init__(f"extended Lengyel solve failed: {status.name}")
        self.status = status
