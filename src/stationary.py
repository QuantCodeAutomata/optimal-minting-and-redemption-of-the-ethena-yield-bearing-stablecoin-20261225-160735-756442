"""Stationary Gaussian law of the closed-loop deviations (N - N*, D - D*, Z - Z*) (Section 5.1)."""

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from src.hjb import Gains, ModelParams

# Linear maps from the state (N, D, Z) to the pairs of Figure 2; E = N - Z.
MARGINALS = {
    "N_D": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    "D_Z": np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    "E_D": np.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
}


def drift_matrix(gains: Gains, p: ModelParams) -> np.ndarray:
    """Drift matrix A of the deviation process."""
    gn, gd, gz = gains.gamma_n, gains.gamma_d, gains.gamma_z
    return np.array([
        [gn, gd, gz],
        [-(p.chi * p.beta + p.mu * gn), -(p.chi + p.mu * gd), -p.mu * gz],
        [0.0, p.delta, 0.0],
    ])


def noise_matrix(p: ModelParams) -> np.ndarray:
    """Noise matrix C for the shocks (W, B)."""
    return np.array([[0.0, 0.0], [p.c, 0.0], [0.0, p.sigma]])


def stationary_covariance(a: np.ndarray, c: np.ndarray, eta: float) -> np.ndarray:
    """Solve A S + S A' + C R C' = 0 (eq. 32) with R the correlation matrix of (W, B)."""
    if np.max(np.linalg.eigvals(a).real) >= 0.0:
        raise ValueError("A is not asymptotically stable: no stationary distribution")
    correlation = np.array([[1.0, eta], [eta, 1.0]])
    covariance = solve_continuous_lyapunov(a, -c @ correlation @ c.T)
    return (covariance + covariance.T) / 2.0


def correlation_of(covariance: np.ndarray, i: int, j: int) -> float:
    """Correlation between components i and j of a covariance matrix."""
    return float(covariance[i, j] / np.sqrt(covariance[i, i] * covariance[j, j]))


def marginal_covariance(covariance: np.ndarray, name: str) -> np.ndarray:
    """2x2 covariance of one of the Figure 2 marginals."""
    transform = MARGINALS[name]
    return transform @ covariance @ transform.T


def stationary_statistics(covariance: np.ndarray, p: ModelParams) -> dict[str, float]:
    """Standard deviations and correlations reported in Section 5.1."""
    sigma_n, sigma_d, sigma_z = np.sqrt(np.diag(covariance))
    error_d = marginal_covariance(covariance, "E_D")
    return {
        "sigma_N": float(sigma_n),
        "sigma_D": float(sigma_d),
        "sigma_Z": float(sigma_z),
        "corr_ND": correlation_of(covariance, 0, 1),
        "corr_DZ": correlation_of(covariance, 1, 2),
        "corr_NZ": correlation_of(covariance, 0, 2),
        "sigma_E": float(np.sqrt(error_d[0, 0])),
        "corr_ED": correlation_of(error_d, 0, 1),
        "beta_sigma_N": float(p.beta * sigma_n),
    }


def mahalanobis_ellipse(covariance: np.ndarray, level: float, n_points: int) -> np.ndarray:
    """Points x (shape 2 x n_points) with x' pinv(S) x = level**2."""
    values, vectors = np.linalg.eigh(np.linalg.pinv(covariance, hermitian=True))
    if np.any(values <= 0.0):
        raise ValueError("degenerate covariance: the level set is not an ellipse")
    angle = np.linspace(0.0, 2.0 * np.pi, n_points)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    return level * vectors @ (circle / np.sqrt(values)[:, None])
