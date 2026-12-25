"""Coefficient system of the quadratic value function and the optimal feedback control.

The ansatz (eqs. 9-10) is
V = a1 n^2 + a2 n d + a3 n z + a4 n + a5 d^2 + a6 d z + a7 d + a8 z^2 + a9 z + a10,
and the optimal control (eqs. 11-12) is linear in (n, d, z).
"""

from typing import NamedTuple

import numpy as np
from scipy.optimize import root

from src import config


class ModelParams(NamedTuple):
    """Model parameters of Table 1."""

    rho: float
    chi: float
    m: float
    c: float
    q: float
    r: float
    mu: float
    lam: float
    phi: float
    beta: float
    nu: float
    delta: float
    sigma: float
    eta: float


class Alphas(NamedTuple):
    """The ten value-function coefficients."""

    a1: float
    a2: float
    a3: float
    a4: float
    a5: float
    a6: float
    a7: float
    a8: float
    a9: float
    a10: float


class Gains(NamedTuple):
    """Feedback coefficients of gamma* = gamma_n N + gamma_d D + gamma_z Z + gamma_0."""

    gamma_n: float
    gamma_d: float
    gamma_z: float
    gamma_0: float


class Equilibrium(NamedTuple):
    """Fixed point of the mean closed-loop dynamics (eqs. 30-31)."""

    d_star: float
    n_star: float
    z_star: float
    e_star: float


def table1_params() -> ModelParams:
    """Return the Table 1 parameters."""
    return ModelParams(
        rho=config.RHO, chi=config.CHI, m=config.M, c=config.C, q=config.Q, r=config.R,
        mu=config.MU, lam=config.LAM, phi=config.PHI, beta=config.BETA, nu=config.NU,
        delta=config.DELTA, sigma=config.SIGMA, eta=config.ETA,
    )


def feedback_gains(alphas: Alphas, p: ModelParams) -> Gains:
    """Feedback coefficients of eq. 11."""
    return Gains(
        gamma_n=(p.mu * (1.0 - alphas.a2) + 2.0 * alphas.a1) / (2.0 * p.lam),
        gamma_d=(alphas.a2 - 2.0 * p.mu * alphas.a5) / (2.0 * p.lam),
        gamma_z=(alphas.a3 - p.mu * alphas.a6) / (2.0 * p.lam),
        gamma_0=(alphas.a4 - p.mu * alphas.a7) / (2.0 * p.lam),
    )


def cascade_residuals(x: np.ndarray, p: ModelParams, printed_eq18: bool = False) -> np.ndarray:
    """Residuals (LHS - RHS) of the ten coefficient equations.

    Order: eqs. 13, 16, 18, 21, 22, 24, 25, 26, 27, 28.

    Collecting the n d monomial of the reduced HJB (eq. 8) gives the term
    gamma_N (alpha_2 - 2 mu alpha_5) in eq. 18. The printed eq. 18 shows gamma_N alone;
    ``printed_eq18=True`` evaluates that printed form.
    """
    al = Alphas(*x)
    gn, gd, gz, g0 = feedback_gains(al, p)
    c_z = 2.0 * p.lam * gz
    c_0 = 2.0 * p.lam * g0
    nd_control_term = gn if printed_eq18 else gn * (al.a2 - 2.0 * p.mu * al.a5)
    chi_beta = p.chi * p.beta
    return np.array([
        p.rho * al.a1 - (-p.phi + chi_beta * (1.0 - al.a2) + p.lam * gn**2),
        (p.rho + 2.0 * p.chi) * al.a5 - p.delta * al.a6
        - (al.a2 - 2.0 * p.mu * al.a5) ** 2 / (4.0 * p.lam),
        (p.rho + p.chi) * al.a2
        - (p.q + p.chi + nd_control_term - 2.0 * chi_beta * al.a5 + p.delta * al.a3),
        (p.rho - gn) * al.a3 + (gn * p.mu + chi_beta) * al.a6 - 2.0 * p.phi,
        -gd * al.a3 + (p.rho + p.chi + gd * p.mu) * al.a6 - 2.0 * p.delta * al.a8,
        p.rho * al.a4 + chi_beta * al.a7 - gn * c_0
        - (p.r + p.chi * p.m * (al.a2 - 1.0) + p.nu * al.a3),
        (p.rho + p.chi) * al.a7 - gd * c_0 - p.delta * al.a9 - p.nu * al.a6
        - 2.0 * p.chi * p.m * al.a5,
        p.rho * al.a9
        - (p.chi * p.m * al.a6 + c_z * c_0 / (2.0 * p.lam) + 2.0 * p.nu * al.a8),
        p.rho * al.a8 - (-p.phi + c_z**2 / (4.0 * p.lam)),
        p.rho * al.a10
        - (p.chi * p.m * al.a7 + p.lam * g0**2 + p.c**2 * al.a5 + p.sigma**2 * al.a8
           + p.eta * p.c * p.sigma * al.a6 + p.nu * al.a9),
    ])


def alpha1_root(a2: float, p: ModelParams) -> float:
    """Admissible (concave, alpha_1 < 0) root of the n^2 equation (eq. 15)."""
    a = p.mu * (1.0 - a2)
    b = p.lam * p.rho - a
    disc = b**2 + 4.0 * p.lam * (p.phi - p.chi * p.beta * (1.0 - a2)) - a**2
    if disc < 0.0:
        raise ValueError(f"eq. 15 has no real root at alpha_2={a2}")
    a1 = (b - np.sqrt(disc)) / 2.0
    if a1 >= 0.0:
        raise ValueError(f"eq. 15 gives a non-concave root alpha_1={a1}")
    return float(a1)


def alpha5_decoupled(a2: float, p: ModelParams) -> float:
    """Admissible root of the d^2 equation when delta = 0 (eq. 17).

    Evaluated as a2^2 / (2 (b + sqrt(disc))), algebraically equal to eq. 17 and free of the
    cancellation caused by its 1 / mu^2 factor.
    """
    chi_star = p.rho + 2.0 * p.chi
    b = p.mu * a2 + p.lam * chi_star
    disc = p.lam * chi_star * (p.lam * chi_star + 2.0 * p.mu * a2)
    return float(a2**2 / (2.0 * (b + np.sqrt(disc))))


def solve_block1_decoupled(p: ModelParams, printed_eq18: bool = False) -> tuple[float, float, float, int]:
    """Fixed-point iteration on eq. 18 with delta = 0.

    The corrected equation is iterated in the form
    a2 = (q + chi - 2 a5 (mu gamma_N + chi beta)) / (rho + chi - gamma_N),
    because iterating a2 directly on its right-hand side diverges for |gamma_N| > rho + chi.

    Returns (alpha_1, alpha_2, alpha_5, iterations).
    """
    a2 = 1.0
    for iteration in range(1, config.FIXED_POINT_MAX_ITER + 1):
        a1 = alpha1_root(a2, p)
        a5 = alpha5_decoupled(a2, p)
        gn = (p.mu * (1.0 - a2) + 2.0 * a1) / (2.0 * p.lam)
        if printed_eq18:
            target = (p.q + p.chi + gn - 2.0 * p.chi * p.beta * a5) / (p.rho + p.chi)
        else:
            numerator = p.q + p.chi - 2.0 * a5 * (p.mu * gn + p.chi * p.beta)
            target = numerator / (p.rho + p.chi - gn)
        updated = a2 + config.FIXED_POINT_DAMPING * (target - a2)
        if abs(updated - a2) < config.FIXED_POINT_TOL:
            return alpha1_root(updated, p), updated, alpha5_decoupled(updated, p), iteration
        a2 = updated
    raise RuntimeError("fixed-point iteration on eq. 18 did not converge")


def solve_decoupled_cascade(p: ModelParams, printed_eq18: bool = False) -> Alphas:
    """Strictly hierarchical solution for delta = 0 (Section 3).

    Block I (fixed point), Block II (2x2 linear), alpha_8 (eq. 27),
    Block III (3x3 linear), alpha_10 (eq. 28).
    """
    if p.delta != 0.0:
        raise ValueError("the hierarchical cascade requires delta = 0")
    a1, a2, a5, _ = solve_block1_decoupled(p, printed_eq18)
    gn = (p.mu * (1.0 - a2) + 2.0 * a1) / (2.0 * p.lam)
    gd = (a2 - 2.0 * p.mu * a5) / (2.0 * p.lam)
    chi_beta = p.chi * p.beta

    block2 = np.array([[p.rho - gn, gn * p.mu + chi_beta],
                       [-gd, p.rho + p.chi + gd * p.mu]])
    a3, a6 = np.linalg.solve(block2, np.array([2.0 * p.phi, 0.0]))

    c_z = a3 - p.mu * a6
    gz = c_z / (2.0 * p.lam)
    a8 = (-p.phi + c_z**2 / (4.0 * p.lam)) / p.rho

    block3 = np.array([
        [p.rho - gn, chi_beta + gn * p.mu, 0.0],
        [-gd, p.rho + p.chi + gd * p.mu, 0.0],
        [-gz, p.mu * gz, p.rho],
    ])
    rhs3 = np.array([
        p.r + p.chi * p.m * (a2 - 1.0) + p.nu * a3,
        2.0 * p.chi * p.m * a5 + p.nu * a6,
        p.chi * p.m * a6 + 2.0 * p.nu * a8,
    ])
    a4, a7, a9 = np.linalg.solve(block3, rhs3)

    g0 = (a4 - p.mu * a7) / (2.0 * p.lam)
    a10 = (p.chi * p.m * a7 + p.lam * g0**2 + p.c**2 * a5 + p.sigma**2 * a8
           + p.eta * p.c * p.sigma * a6 + p.nu * a9) / p.rho
    return Alphas(*(float(v) for v in (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10)))


def solve_newton(p: ModelParams, initial_guess: np.ndarray, printed_eq18: bool = False) -> Alphas:
    """Joint Newton-type solve (scipy.optimize.root, MINPACK hybr) of all ten equations."""
    solution = root(cascade_residuals, np.asarray(initial_guess, dtype=float),
                    args=(p, printed_eq18), method="hybr", tol=config.NEWTON_XTOL)
    residual = float(np.max(np.abs(cascade_residuals(solution.x, p, printed_eq18))))
    if not residual < config.RESIDUAL_TOL:
        raise RuntimeError(f"coefficient solve failed: residual {residual:.3e}; {solution.message}")
    return Alphas(*(float(v) for v in solution.x))


def is_admissible(alphas: Alphas, p: ModelParams) -> bool:
    """Concavity in n, gamma_N < 0 and gamma_Z > 0 (the signs reported in Section 5)."""
    gains = feedback_gains(alphas, p)
    return alphas.a1 < 0.0 and gains.gamma_n < 0.0 and gains.gamma_z > 0.0


def solve_coefficients(p: ModelParams, printed_eq18: bool = False) -> Alphas:
    """Solve the coefficient system, starting from the delta = 0 cascade (Remark 3)."""
    guess = solve_decoupled_cascade(p._replace(delta=0.0), printed_eq18)
    alphas = solve_newton(p, np.array(guess), printed_eq18)
    if not is_admissible(alphas, p):
        raise RuntimeError(f"inadmissible root: {feedback_gains(alphas, p)}")
    return alphas


def alpha8_quadratic_roots(gains: Gains, p: ModelParams) -> list[tuple[float, float]]:
    """Remark 3: substitute eq. 23 into eq. 27 at given (gamma_N, gamma_D).

    Returns the real roots as (alpha_8, gamma_Z) pairs.
    """
    gn, gd = gains.gamma_n, gains.gamma_d
    chi_beta = p.chi * p.beta
    det = (p.rho - gn) * (p.rho + p.chi + gd * p.mu) + gd * (gn * p.mu + chi_beta)
    intercept = 2.0 * p.phi * (p.rho + p.chi) / det
    slope = 2.0 * p.delta * (p.mu * p.rho + chi_beta) / det
    if slope == 0.0:
        a8 = (-p.phi + intercept**2 / (4.0 * p.lam)) / p.rho
        return [(a8, intercept / (2.0 * p.lam))]
    coefficients = [slope**2, -(2.0 * intercept * slope + 4.0 * p.lam * p.rho),
                    intercept**2 - 4.0 * p.lam * p.phi]
    return [(float(a8.real), float((intercept - slope * a8.real) / (2.0 * p.lam)))
            for a8 in np.roots(coefficients) if a8.imag == 0.0]


def survey_roots(p: ModelParams, printed_eq18: bool, trials: int, seed: int) -> list[Alphas]:
    """Distinct real roots of the coupled block found from random starting points.

    Blocks I, II and alpha_8 do not involve the remaining coefficients, so the search runs
    on (a1, a2, a3, a5, a6, a8). The returned a4, a7, a9 and a10 are NaN.
    """
    core = [0, 1, 2, 4, 5, 7]
    core_equations = [0, 1, 2, 3, 4, 8]

    def core_residuals(y: np.ndarray) -> np.ndarray:
        x = np.zeros(10)
        x[core] = y
        return cascade_residuals(x, p, printed_eq18)[core_equations]

    rng = np.random.default_rng(seed)
    low, high = config.MULTISTART_LOG10_SCALE
    found: list[np.ndarray] = []
    for _ in range(trials):
        start = rng.standard_normal(6) * 10.0 ** rng.uniform(low, high, 6)
        solution = root(core_residuals, start, method="hybr", tol=config.NEWTON_XTOL)
        if np.max(np.abs(core_residuals(solution.x))) >= config.RESIDUAL_TOL:
            continue
        if not any(np.allclose(solution.x, other, rtol=1e-5, atol=1e-8) for other in found):
            found.append(solution.x)
    roots = []
    for y in sorted(found, key=tuple):
        x = np.full(10, np.nan)
        x[core] = y
        roots.append(Alphas(*(float(v) for v in x)))
    return roots


def hjb_residual(
    alphas: Alphas, p: ModelParams, d: np.ndarray, n: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """LHS - RHS of the HJB equation (6) for the quadratic ansatz at the states (d, n, z).

    Uses eq. 6 with the maximiser of eq. 7 and no monomial equation, so it checks any
    coefficient vector independently of eqs. 13-28.
    """
    a = alphas
    value = (a.a1 * n**2 + a.a2 * n * d + a.a3 * n * z + a.a4 * n + a.a5 * d**2
             + a.a6 * d * z + a.a7 * d + a.a8 * z**2 + a.a9 * z + a.a10)
    v_d = a.a2 * n + 2.0 * a.a5 * d + a.a6 * z + a.a7
    v_n = 2.0 * a.a1 * n + a.a2 * d + a.a3 * z + a.a4
    v_z = a.a3 * n + a.a6 * d + 2.0 * a.a8 * z + a.a9
    gamma = (p.mu * n - p.mu * v_d + v_n) / (2.0 * p.lam)
    rhs = (((p.q + p.chi) * d - p.chi * p.m + p.chi * p.beta * n + p.r + p.mu * gamma) * n
           - p.lam * gamma**2 - p.phi * (n - z) ** 2
           + (-p.chi * (d - p.m + p.beta * n) - p.mu * gamma) * v_d
           + gamma * v_n + (p.nu + p.delta * d) * v_z
           + p.c**2 * a.a5 + p.sigma**2 * a.a8 + p.eta * p.c * p.sigma * a.a6)
    return p.rho * value - rhs


def equilibrium(gains: Gains, p: ModelParams) -> Equilibrium:
    """Equilibrium of the mean dynamics: eq. 30, N* = (m + nu/delta)/beta and eq. 31."""
    if p.delta == 0.0 or p.beta == 0.0:
        raise ValueError("the equilibrium requires delta > 0 and beta > 0")
    d_star = -p.nu / p.delta
    n_star = (p.m + p.nu / p.delta) / p.beta
    z_star = -(gains.gamma_n * n_star + gains.gamma_d * d_star + gains.gamma_0) / gains.gamma_z
    return Equilibrium(d_star, n_star, z_star, n_star - z_star)
