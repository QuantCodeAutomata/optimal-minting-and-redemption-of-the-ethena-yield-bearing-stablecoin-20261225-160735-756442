"""Experiment 1: coefficient system and optimal feedback coefficients under Table 1."""

from pathlib import Path

import numpy as np

from src import config
from src.hjb import (
    Alphas, ModelParams, alpha8_quadratic_roots, cascade_residuals, equilibrium,
    feedback_gains, hjb_residual, is_admissible, solve_coefficients, survey_roots,
    table1_params,
)
from src.reporting import RESULTS_DIR, comparison_row, write_csv, write_json

FORMS = (("derived_from_hjb", False), ("as_printed", True))


def max_hjb_residual(alphas: Alphas, p: ModelParams) -> float:
    """Largest absolute residual of eq. 6 over random states."""
    rng = np.random.default_rng(config.HJB_CHECK_SEED)
    size = config.HJB_CHECK_STATES
    d = rng.uniform(-config.HJB_CHECK_RANGE_D, config.HJB_CHECK_RANGE_D, size)
    n, z = rng.uniform(-config.HJB_CHECK_RANGE_NZ, config.HJB_CHECK_RANGE_NZ, (2, size))
    return float(np.max(np.abs(hjb_residual(alphas, p, d, n, z))))


def form_row(name: str, printed: bool, p: ModelParams) -> dict[str, object]:
    """Solution of the system with one form of eq. 18."""
    alphas = solve_coefficients(p, printed)
    return {
        "eq18_form": name,
        **feedback_gains(alphas, p)._asdict(),
        "max_equation_residual": float(np.max(np.abs(cascade_residuals(np.array(alphas), p, printed)))),
        "max_hjb_eq6_residual": max_hjb_residual(alphas, p),
    }


def root_rows(p: ModelParams) -> list[dict[str, object]]:
    """Distinct real roots of Blocks I, II and alpha_8 for both forms of eq. 18."""
    rows = []
    for name, printed in FORMS:
        roots = survey_roots(p, printed, config.MULTISTART_TRIALS, config.MULTISTART_SEED)
        for alphas in roots:
            gains = feedback_gains(alphas, p)
            rows.append({
                "eq18_form": name, "alpha_1": alphas.a1, "alpha_2": alphas.a2,
                "alpha_8": alphas.a8, "gamma_N": gains.gamma_n, "gamma_D": gains.gamma_d,
                "gamma_Z": gains.gamma_z, "admissible": is_admissible(alphas, p),
            })
    return rows


def run(results_dir: Path = RESULTS_DIR) -> dict[str, object]:
    """Solve, compare with the paper and write the result files."""
    p = table1_params()
    alphas = solve_coefficients(p)
    gains = feedback_gains(alphas, p)
    point = equilibrium(gains, p)
    n_max = p.m / p.beta
    computed = [
        ("gamma_N", config.PAPER_GAMMA_N, gains.gamma_n),
        ("gamma_D", config.PAPER_GAMMA_D, gains.gamma_d),
        ("gamma_Z", config.PAPER_GAMMA_Z, gains.gamma_z),
        ("gamma_0", config.PAPER_GAMMA_0, gains.gamma_0),
        ("gamma_N_plus_gamma_Z", config.PAPER_GAMMA_N_TILDE, gains.gamma_n + gains.gamma_z),
        ("D_star", config.PAPER_D_STAR, point.d_star),
        ("N_star", config.PAPER_N_STAR, point.n_star),
        ("N_max", config.PAPER_N_MAX, n_max),
        ("mu_gamma_D", config.PAPER_MU_GAMMA_D, p.mu * gains.gamma_d),
    ]
    rows = [comparison_row(*item) for item in computed]
    forms = [form_row(name, printed, p) for name, printed in FORMS]
    metrics = {
        "alphas": alphas._asdict(),
        "gains": gains._asdict(),
        "equilibrium": point._asdict(),
        "N_max": n_max,
        "N_star_exceeds_N_max": point.n_star > n_max,
        "concave_in_n": alphas.a1 < 0.0,
        "max_equation_residual": forms[0]["max_equation_residual"],
        "max_hjb_eq6_residual": forms[0]["max_hjb_eq6_residual"],
        "alpha8_quadratic_roots": [
            {"alpha_8": a8, "gamma_Z": gz, "admissible": gz > 0.0}
            for a8, gz in alpha8_quadratic_roots(gains, p)
        ],
    }
    write_csv(results_dir / "exp1_comparison.csv", rows)
    write_csv(results_dir / "exp1_eq18_forms.csv", forms)
    write_csv(results_dir / "exp1_roots.csv", root_rows(p))
    write_json(results_dir / "exp1_metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    run()
    print("Experiment 1 written to results/exp1_*")
