import numpy as np
import pytest

from src import config
from src.hjb import (
    ModelParams, alpha1_root, alpha5_decoupled, alpha8_quadratic_roots, cascade_residuals, equilibrium,
    feedback_gains, hjb_residual, is_admissible, solve_coefficients, solve_decoupled_cascade,
    solve_newton, survey_roots, table1_params,
)

PARAMS = table1_params()
PARAMETER_SETS = [
    PARAMS,
    PARAMS._replace(nu=0.0),
    PARAMS._replace(delta=0.1, beta=2e-4),
    PARAMS._replace(chi=3.0, phi=0.3, eta=0.4),
]


def _states(seed: int = 7, size: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, size), rng.uniform(-200, 200, size), rng.uniform(-200, 200, size)


@pytest.mark.parametrize("params", PARAMETER_SETS)
def test_solution_satisfies_hjb_equation(params: ModelParams) -> None:
    alphas = solve_coefficients(params)
    assert np.max(np.abs(hjb_residual(alphas, params, *_states()))) < 1e-7


def test_printed_eq18_does_not_satisfy_hjb_equation() -> None:
    alphas = solve_coefficients(PARAMS, printed_eq18=True)
    assert np.max(np.abs(cascade_residuals(np.array(alphas), PARAMS, True))) < 1e-9
    assert np.max(np.abs(hjb_residual(alphas, PARAMS, *_states()))) > 1.0


def test_gains_match_section5() -> None:
    gains = feedback_gains(solve_coefficients(PARAMS), PARAMS)
    reported = (config.PAPER_GAMMA_N, config.PAPER_GAMMA_D, config.PAPER_GAMMA_Z,
                config.PAPER_GAMMA_0)
    for value, (paper, half_unit) in zip(gains, reported):
        assert abs(value - paper) <= half_unit


def test_solution_is_concave_with_expected_signs() -> None:
    alphas = solve_coefficients(PARAMS)
    gains = feedback_gains(alphas, PARAMS)
    assert alphas.a1 < 0 and is_admissible(alphas, PARAMS)
    assert gains.gamma_n < 0 < gains.gamma_z
    assert gains.gamma_d > 0 and gains.gamma_0 > 0


@pytest.mark.parametrize("delta", [0.0, 0.5])
def test_only_gamma0_depends_on_nu(delta: float) -> None:
    gains = [feedback_gains(solve_coefficients(PARAMS._replace(delta=delta, nu=nu)), PARAMS)
             for nu in (0.0, 0.5, 1.0)]
    for field in ("gamma_n", "gamma_d", "gamma_z"):
        values = [getattr(g, field) for g in gains]
        assert np.ptp(values) < 1e-9 * abs(values[0])
    steps = np.diff([g.gamma_0 for g in gains])
    assert steps[0] > 0 and steps[0] == pytest.approx(steps[1], rel=1e-8)


@pytest.mark.parametrize("beta", [0.0, 5e-5])
def test_hierarchical_cascade_matches_joint_newton(beta: float) -> None:
    params = PARAMS._replace(delta=0.0, beta=beta)
    start = np.zeros(10)
    start[0] = -np.sqrt(params.lam * params.phi)
    joint = solve_newton(params, start)
    np.testing.assert_allclose(solve_decoupled_cascade(params), joint, rtol=1e-8)


def test_hierarchical_cascade_rejects_flow_feedback() -> None:
    with pytest.raises(ValueError):
        solve_decoupled_cascade(PARAMS)


def test_newton_failure_is_raised() -> None:
    with pytest.raises(RuntimeError):
        solve_newton(PARAMS, np.full(10, np.nan))


@pytest.mark.parametrize("a2", [-2.0, 0.0, 0.187, 1.0, 3.0])
def test_alpha1_solves_eq14_and_is_concave(a2: float) -> None:
    a1 = alpha1_root(a2, PARAMS)
    a = PARAMS.mu * (1 - a2)
    value = (4 * a1**2 + (4 * a - 4 * PARAMS.lam * PARAMS.rho) * a1 + a**2
             - 4 * PARAMS.lam * (PARAMS.phi - PARAMS.chi * PARAMS.beta * (1 - a2)))
    assert a1 < 0 and abs(value) < 1e-15


def test_alpha1_without_real_root_raises() -> None:
    with pytest.raises(ValueError):
        alpha1_root(1.0, PARAMS._replace(phi=-1.0))


@pytest.mark.parametrize("a2", [0.0, 0.187, 2.0])
def test_alpha5_solves_eq17_quadratic(a2: float) -> None:
    a5 = alpha5_decoupled(a2, PARAMS)
    chi_star = PARAMS.rho + 2 * PARAMS.chi
    value = (4 * PARAMS.mu**2 * a5**2 - (4 * PARAMS.mu * a2 + 4 * PARAMS.lam * chi_star) * a5
             + a2**2)
    assert abs(value) < 1e-14
    printed = (PARAMS.mu * a2 + PARAMS.lam * chi_star
               - np.sqrt(PARAMS.lam * chi_star * (PARAMS.lam * chi_star + 2 * PARAMS.mu * a2)))
    assert a5 == pytest.approx(printed / (2 * PARAMS.mu**2), rel=1e-6, abs=1e-9)


def test_remark3_quadratic_contains_newton_alpha8() -> None:
    alphas = solve_coefficients(PARAMS)
    gains = feedback_gains(alphas, PARAMS)
    admissible = [a8 for a8, gz in alpha8_quadratic_roots(gains, PARAMS) if gz > 0]
    assert len(admissible) == 1
    assert admissible[0] == pytest.approx(alphas.a8, rel=1e-8)


def test_survey_finds_the_solution_and_only_valid_roots() -> None:
    roots = survey_roots(PARAMS, False, 300, 0)
    solution = solve_coefficients(PARAMS)
    assert any(np.isclose(r.a2, solution.a2) and np.isclose(r.a8, solution.a8) for r in roots)
    assert sum(is_admissible(r, PARAMS) for r in roots) == 1


def test_equilibrium_has_zero_mean_drift() -> None:
    gains = feedback_gains(solve_coefficients(PARAMS), PARAMS)
    point = equilibrium(gains, PARAMS)
    control = (gains.gamma_n * point.n_star + gains.gamma_d * point.d_star
               + gains.gamma_z * point.z_star + gains.gamma_0)
    basis_drift = -PARAMS.chi * (point.d_star - PARAMS.m + PARAMS.beta * point.n_star)
    assert control == pytest.approx(0.0, abs=1e-7)
    assert basis_drift - PARAMS.mu * control == pytest.approx(0.0, abs=1e-10)
    assert PARAMS.nu + PARAMS.delta * point.d_star == 0.0
    assert point.n_star > PARAMS.m / PARAMS.beta


def test_equilibrium_requires_flow_feedback() -> None:
    gains = feedback_gains(solve_coefficients(PARAMS), PARAMS)
    with pytest.raises(ValueError):
        equilibrium(gains, PARAMS._replace(delta=0.0))
