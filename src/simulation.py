"""Euler-Maruyama simulation of the closed-loop state (Section 5) and its statistics."""

from typing import NamedTuple

import numpy as np

from src.hjb import Gains, ModelParams


class Paths(NamedTuple):
    """State paths, each of shape (n_steps + 1, n_paths), except the time grid ``t``."""

    t: np.ndarray
    d: np.ndarray
    n: np.ndarray
    z: np.ndarray
    x: np.ndarray
    d_uncontrolled: np.ndarray


def optimal_control(gains: Gains, d: np.ndarray, n: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Feedback control of eq. 12."""
    return gains.gamma_n * n + gains.gamma_d * d + gains.gamma_z * z + gains.gamma_0


def simulate_closed_loop(
    gains: Gains,
    p: ModelParams,
    initial_state: tuple[float, float, float, float],
    dw: np.ndarray,
    db: np.ndarray,
    dt: float,
    post_update_position: bool = False,
) -> Paths:
    """Simulate (D, N, Z, X) and the uncontrolled basis D0 driven by the same W.

    ``initial_state`` is (D_0, N_0, Z_0, X_0). By default every right-hand side uses the
    state at the start of the step. ``post_update_position=True`` uses the updated N in the
    crowding drift of D and D0.
    """
    if dw.shape != db.shape or dw.ndim != 2:
        raise ValueError("dw and db must be 2-D arrays of equal shape (n_steps, n_paths)")
    n_steps, n_paths = dw.shape
    shape = (n_steps + 1, n_paths)
    d, n, z, x, d0 = (np.empty(shape) for _ in range(5))
    d[0], n[0], z[0], x[0] = initial_state
    d0[0] = initial_state[0]
    for k in range(n_steps):
        control = optimal_control(gains, d[k], n[k], z[k])
        n[k + 1] = n[k] + control * dt
        crowding_position = n[k + 1] if post_update_position else n[k]
        d[k + 1] = (d[k] + (-p.chi * (d[k] - p.m + p.beta * crowding_position)
                            - p.mu * control) * dt + p.c * dw[k])
        d0[k + 1] = (d0[k] - p.chi * (d0[k] - p.m + p.beta * crowding_position) * dt
                     + p.c * dw[k])
        z[k + 1] = z[k] + (p.nu + p.delta * d[k]) * dt + p.sigma * db[k]
        income = (p.q + p.chi) * d[k] - p.chi * p.m + p.chi * p.beta * n[k] + p.r + p.mu * control
        x[k + 1] = x[k] + income * n[k] * dt - p.lam * control**2 * dt - p.c * n[k] * dw[k]
    return Paths(dt * np.arange(n_steps + 1), d, n, z, x, d0)


def normalized_pnl(paths: Paths, price: float) -> np.ndarray:
    """X_t / (S N_t), shape (n_steps + 1, n_paths)."""
    if np.any(paths.n <= 0.0):
        raise ValueError("X/(S N) is undefined for a non-positive position")
    return paths.x / (price * paths.n)


def pnl_statistics(terminal: np.ndarray) -> dict[str, float]:
    """Cross-replication statistics of the terminal normalised P&L."""
    if terminal.size < 2:
        raise ValueError("need at least two replications")
    return {
        "n_replications": int(terminal.size),
        "mean": float(terminal.mean()),
        "std": float(terminal.std(ddof=1)),
        "min": float(terminal.min()),
        "max": float(terminal.max()),
        "n_positive": int(np.sum(terminal > 0.0)),
    }


def path_diagnostics(paths: Paths, p: ModelParams, gap_closed_fraction: float) -> dict[str, float]:
    """Tracking and basis diagnostics, averaged over paths."""
    error = paths.n - paths.z
    threshold = gap_closed_fraction * np.abs(error[0])
    closed = np.abs(error) <= threshold
    if not np.all(closed.any(axis=0)):
        raise ValueError("the initial tracking gap never closes within the horizon")
    first_closed = closed.argmax(axis=0)
    after = np.arange(error.shape[0])[:, None] >= first_closed
    return {
        "time_to_close_gap": float(np.mean(paths.t[first_closed])),
        "rms_tracking_error_after_close": float(np.sqrt(np.mean(error[after] ** 2))),
        "max_abs_tracking_error_after_close": float(np.max(np.abs(error[after]))),
        "rms_basis_minus_uncontrolled": float(np.sqrt(np.mean((paths.d - paths.d_uncontrolled) ** 2))),
        "mean_within_path_std_basis": float(np.mean(paths.d.std(axis=0))),
        "mean_basis": float(paths.d.mean()),
        "mean_uncontrolled_basis": float(paths.d_uncontrolled.mean()),
        "mean_crowded_level": float(p.m - p.beta * paths.n.mean()),
    }


def pnl_decomposition(
    paths: Paths, gains: Gains, p: ModelParams, dw: np.ndarray, price: float
) -> dict[str, float]:
    """Path average of each term of dX (eq. 4), accumulated to T and divided by S N_T."""
    dt = paths.t[1] - paths.t[0]
    d, n, z = paths.d[:-1], paths.n[:-1], paths.z[:-1]
    control = optimal_control(gains, d, n, z)
    terms = {
        "staking_yield": p.r * n * dt,
        "funding_carry": (p.q + p.chi) * d * n * dt,
        "basis_reversion_level": -p.chi * p.m * n * dt,
        "crowding_mark_to_market": p.chi * p.beta * n**2 * dt,
        "permanent_impact": p.mu * control * n * dt,
        "temporary_impact_cost": -p.lam * control**2 * dt,
        "basis_noise": -p.c * n * dw,
    }
    scale = price * paths.n[-1]
    return {name: float(np.mean(value.sum(axis=0) / scale)) for name, value in terms.items()}
