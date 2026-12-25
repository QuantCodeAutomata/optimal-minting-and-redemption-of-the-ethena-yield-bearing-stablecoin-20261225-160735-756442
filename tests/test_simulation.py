import numpy as np
import pytest
from scipy.linalg import expm

from data.generate_synthetic import brownian_increments
from src.hjb import ModelParams, feedback_gains, solve_coefficients, table1_params
from src.simulation import (
    Paths, normalized_pnl, path_diagnostics, pnl_decomposition, pnl_statistics, simulate_closed_loop,
)

PARAMS = table1_params()
GAINS = feedback_gains(solve_coefficients(PARAMS), PARAMS)
INITIAL = (0.01, 90.0, 100.0, 0.0)


def _run(
    n_steps: int = 1000, n_paths: int = 3, seed: int = 5, params: ModelParams = PARAMS,
    **kwargs: object,
) -> tuple[Paths, np.ndarray, np.ndarray]:
    dt = 1.0 / n_steps
    dw, db = brownian_increments(n_steps, dt, n_paths, 0.0, seed)
    return simulate_closed_loop(GAINS, params, INITIAL, dw, db, dt, **kwargs), dw, db


def test_increment_moments_and_correlation() -> None:
    dw, db = brownian_increments(20000, 1e-3, 5, 0.6, 3)
    assert dw.shape == db.shape == (20000, 5)
    assert dw.var() == pytest.approx(1e-3, rel=0.02)
    assert np.corrcoef(dw.ravel(), db.ravel())[0, 1] == pytest.approx(0.6, abs=0.01)


def test_increments_of_a_path_do_not_depend_on_path_count() -> None:
    few, _ = brownian_increments(50, 1e-3, 2, 0.0, 9)
    many, _ = brownian_increments(50, 1e-3, 7, 0.0, 9)
    np.testing.assert_array_equal(few, many[:, :2])


@pytest.mark.parametrize("arguments", [(0, 1e-3, 1, 0.0), (5, 0.0, 1, 0.0), (5, 1e-3, 1, 1.5)])
def test_invalid_increment_arguments_raise(arguments: tuple) -> None:
    with pytest.raises(ValueError):
        brownian_increments(*arguments, seed=0)


def test_single_step_matches_state_equations() -> None:
    dt, dw, db = 0.01, np.array([[0.05]]), np.array([[-0.02]])
    paths = simulate_closed_loop(GAINS, PARAMS, INITIAL, dw, db, dt)
    d, n, z, _ = INITIAL
    p = PARAMS
    control = GAINS.gamma_n * n + GAINS.gamma_d * d + GAINS.gamma_z * z + GAINS.gamma_0
    drift = -p.chi * (d - p.m + p.beta * n)
    assert paths.n[1, 0] == pytest.approx(n + control * dt)
    assert paths.d[1, 0] == pytest.approx(d + (drift - p.mu * control) * dt + p.c * 0.05)
    assert paths.d_uncontrolled[1, 0] == pytest.approx(d + drift * dt + p.c * 0.05)
    assert paths.z[1, 0] == pytest.approx(z + (p.nu + p.delta * d) * dt - p.sigma * 0.02)
    income = ((p.q + p.chi) * d - p.chi * p.m + p.chi * p.beta * n + p.r + p.mu * control) * n
    assert paths.x[1, 0] == pytest.approx(income * dt - p.lam * control**2 * dt - p.c * n * 0.05)


def test_no_look_ahead() -> None:
    n_steps = 200
    dw, db = brownian_increments(n_steps, 0.005, 2, 0.0, 1)
    changed_w, changed_b = dw.copy(), db.copy()
    changed_w[100:] += 1.0
    changed_b[100:] -= 1.0
    first = simulate_closed_loop(GAINS, PARAMS, INITIAL, dw, db, 0.005)
    second = simulate_closed_loop(GAINS, PARAMS, INITIAL, changed_w, changed_b, 0.005)
    for name in ("d", "n", "z", "x", "d_uncontrolled"):
        np.testing.assert_array_equal(getattr(first, name)[:101], getattr(second, name)[:101])


def test_noise_free_path_converges_to_linear_ode() -> None:
    p = PARAMS
    matrix = np.array([
        [GAINS.gamma_n, GAINS.gamma_d, GAINS.gamma_z, GAINS.gamma_0],
        [-(p.chi * p.beta + p.mu * GAINS.gamma_n), -(p.chi + p.mu * GAINS.gamma_d),
         -p.mu * GAINS.gamma_z, p.chi * p.m - p.mu * GAINS.gamma_0],
        [0.0, p.delta, 0.0, p.nu],
        [0.0, 0.0, 0.0, 0.0],
    ])
    exact = expm(matrix) @ np.array([INITIAL[1], INITIAL[0], INITIAL[2], 1.0])
    errors = []
    for n_steps in (1000, 4000):
        zeros = np.zeros((n_steps, 1))
        paths = simulate_closed_loop(GAINS, p, INITIAL, zeros, zeros, 1.0 / n_steps)
        final = np.array([paths.n[-1, 0], paths.d[-1, 0], paths.z[-1, 0]])
        errors.append(np.abs(final - exact[:3]).max())
    assert errors[1] < errors[0] / 3 and errors[0] < 0.05


def test_controlled_equals_uncontrolled_basis_without_permanent_impact() -> None:
    paths, _, _ = _run(params=PARAMS._replace(mu=0.0))
    np.testing.assert_allclose(paths.d, paths.d_uncontrolled)


def test_position_timing_choice_has_a_small_effect() -> None:
    pre, _, _ = _run()
    post, _, _ = _run(post_update_position=True)
    assert 0 < np.abs(pre.d - post.d).max() < 1e-4


def test_position_tracks_target_and_pnl_grows() -> None:
    paths, _, _ = _run(n_paths=20)
    result = path_diagnostics(paths, PARAMS, 0.1)
    assert result["time_to_close_gap"] < 0.3
    assert result["rms_tracking_error_after_close"] < 3.0
    assert normalized_pnl(paths, 1.0)[-1].mean() > 0


def test_pnl_decomposition_adds_up_to_terminal_pnl() -> None:
    paths, dw, _ = _run(n_paths=4)
    parts = pnl_decomposition(paths, GAINS, PARAMS, dw, 1.0)
    assert sum(parts.values()) == pytest.approx(normalized_pnl(paths, 1.0)[-1].mean(), rel=1e-10)
    assert parts["temporary_impact_cost"] < 0 < parts["staking_yield"]


def test_statistics_and_their_input_checks() -> None:
    stats = pnl_statistics(np.array([-1.0, 1.0, 3.0]))
    assert (stats["mean"], stats["std"], stats["n_positive"]) == (1.0, 2.0, 2)
    with pytest.raises(ValueError):
        pnl_statistics(np.array([1.0]))


def test_non_positive_position_is_rejected() -> None:
    zeros = np.zeros((1, 1))
    paths = simulate_closed_loop(GAINS, PARAMS, (0.0, 0.0, 0.0, 0.0), zeros, zeros, 1e-3)
    with pytest.raises(ValueError):
        normalized_pnl(paths, 1.0)


def test_mismatched_increments_are_rejected() -> None:
    with pytest.raises(ValueError):
        simulate_closed_loop(GAINS, PARAMS, INITIAL, np.zeros((3, 1)), np.zeros((4, 1)), 0.1)
