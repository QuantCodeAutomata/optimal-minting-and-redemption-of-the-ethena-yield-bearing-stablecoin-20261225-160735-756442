import numpy as np
import pytest

from src.hjb import equilibrium, feedback_gains, solve_coefficients, table1_params
from src.stationary import (
    drift_matrix, mahalanobis_ellipse, marginal_covariance, noise_matrix,
    stationary_covariance, stationary_statistics,
)

PARAMS = table1_params()
GAINS = feedback_gains(solve_coefficients(PARAMS), PARAMS)
A = drift_matrix(GAINS, PARAMS)
SIGMA = stationary_covariance(A, noise_matrix(PARAMS), PARAMS.eta)


def test_drift_matrix_matches_state_equations() -> None:
    point = equilibrium(GAINS, PARAMS)
    deviation = np.array([3.0, 0.02, -5.0])
    n, d, z = np.array([point.n_star, point.d_star, point.z_star]) + deviation
    control = GAINS.gamma_n * n + GAINS.gamma_d * d + GAINS.gamma_z * z + GAINS.gamma_0
    drift = np.array([
        control,
        -PARAMS.chi * (d - PARAMS.m + PARAMS.beta * n) - PARAMS.mu * control,
        PARAMS.nu + PARAMS.delta * d,
    ])
    np.testing.assert_allclose(A @ deviation, drift, rtol=1e-8)


def test_covariance_is_positive_definite_and_solves_eq32() -> None:
    c = noise_matrix(PARAMS)
    assert np.all(np.linalg.eigvalsh(SIGMA) > 0)
    assert np.max(np.abs(A @ SIGMA + SIGMA @ A.T + c @ c.T)) < 1e-6


def test_covariance_of_independent_ou_processes() -> None:
    rates = np.array([1.0, 4.0, 2.0])
    noise = np.array([[2.0, 0.0], [0.0, 3.0], [0.0, 0.0]])
    covariance = stationary_covariance(-np.diag(rates), noise, 0.0)
    np.testing.assert_allclose(np.diag(covariance), [2.0, 9.0 / 8.0, 0.0], atol=1e-12)


def test_noise_correlation_enters_the_covariance() -> None:
    noise = np.array([[1.0, 0.0], [0.0, 1.0]])
    covariance = stationary_covariance(-np.eye(2), noise, 0.5)
    np.testing.assert_allclose(covariance, [[0.5, 0.25], [0.25, 0.5]])


def test_unstable_system_is_rejected() -> None:
    with pytest.raises(ValueError):
        stationary_covariance(np.eye(3), noise_matrix(PARAMS), 0.0)


def test_statistics_have_reported_signs_and_magnitudes() -> None:
    stats = stationary_statistics(SIGMA, PARAMS)
    assert stats["corr_ND"] < 0 and stats["corr_DZ"] < 0 and stats["corr_ED"] > 0
    assert 0.999999 < stats["corr_NZ"] <= 1.0
    assert stats["sigma_E"] < stats["sigma_N"] / 500
    assert stats["beta_sigma_N"] == pytest.approx(stats["sigma_D"], rel=0.1)


@pytest.mark.parametrize("name", ["N_D", "D_Z", "E_D"])
@pytest.mark.parametrize("level", [1.0, 3.0])
def test_ellipse_lies_on_the_mahalanobis_level_set(name: str, level: float) -> None:
    sub = marginal_covariance(SIGMA, name)
    points = mahalanobis_ellipse(sub, level, 50)
    distance = np.einsum("ik,ij,jk->k", points, np.linalg.pinv(sub), points)
    np.testing.assert_allclose(distance, level**2, rtol=1e-6)


def test_degenerate_ellipse_is_rejected() -> None:
    with pytest.raises(ValueError):
        mahalanobis_ellipse(np.array([[1.0, 1.0], [1.0, 1.0]]), 1.0, 10)
