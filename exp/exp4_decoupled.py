"""Experiment 4: hierarchical cascade for delta = 0 and the dependence of the gains on nu."""

from pathlib import Path

import numpy as np

from src import config
from src.hjb import (
    Alphas, ModelParams, cascade_residuals, feedback_gains, solve_block1_decoupled,
    solve_coefficients, solve_decoupled_cascade, solve_newton, table1_params,
)
from src.reporting import RESULTS_DIR, write_csv, write_json


def independent_start(p: ModelParams) -> np.ndarray:
    """Newton starting point that does not use the cascade: the static alpha_1, zeros elsewhere."""
    start = np.zeros(10)
    start[0] = -np.sqrt(p.lam * p.phi)
    return start


def cross_validation_rows(p: ModelParams) -> list[dict[str, object]]:
    """Hierarchical against joint Newton solution for one delta = 0 parameter set."""
    hierarchical = solve_decoupled_cascade(p)
    joint = solve_newton(p, independent_start(p))
    return [
        {"nu": p.nu, "beta": p.beta, "coefficient": name, "hierarchical": h, "joint_newton": j,
         "relative_difference": abs(h - j) / abs(h)}
        for name, h, j in zip(Alphas._fields, hierarchical, joint)
    ]


def nu_rows(p: ModelParams) -> list[dict[str, object]]:
    """Gains and affine coefficients across nu, for delta = 0 and for the Table 1 delta."""
    rows = []
    for delta in (0.0, p.delta):
        for nu in config.NU_GRID:
            case = p._replace(delta=delta, nu=nu)
            alphas = solve_decoupled_cascade(case) if delta == 0.0 else solve_coefficients(case)
            rows.append({
                "delta": delta, "nu": nu, **feedback_gains(alphas, case)._asdict(),
                "alpha_4": alphas.a4, "alpha_7": alphas.a7, "alpha_10": alphas.a10,
            })
    return rows


def spread(rows: list[dict[str, object]], delta: float, key: str) -> float:
    """Range of ``key`` across nu at a given delta."""
    values = [row[key] for row in rows if row["delta"] == delta]
    return float(max(values) - min(values))


def run(results_dir: Path = RESULTS_DIR) -> dict[str, object]:
    """Cross-validate, vary nu, remove crowding and write the result files."""
    base = table1_params()
    p = base._replace(delta=0.0)
    cross = [row for nu in config.NU_GRID for row in cross_validation_rows(p._replace(nu=nu))]
    uncrowded = cross_validation_rows(p._replace(beta=0.0))
    by_nu = nu_rows(base)
    worst = max(row["relative_difference"] for row in cross + uncrowded)
    *_, iterations = solve_block1_decoupled(p)
    cascade = solve_decoupled_cascade(p)
    metrics = {
        "max_relative_difference": worst,
        "methods_agree": bool(worst <= config.CROSS_CHECK_RTOL),
        "block1_fixed_point_iterations": iterations,
        "max_equation_residual": float(np.max(np.abs(cascade_residuals(np.array(cascade), p)))),
        "alpha_8": cascade.a8,
        "spread_across_nu": {
            f"delta_{delta:g}": {key: spread(by_nu, delta, key)
                                 for key in ("gamma_n", "gamma_d", "gamma_z", "gamma_0")}
            for delta in (0.0, base.delta)
        },
        "uncrowded_gains": feedback_gains(solve_decoupled_cascade(p._replace(beta=0.0)), p)._asdict(),
    }
    write_csv(results_dir / "exp4_cross_validation.csv", cross + uncrowded)
    write_csv(results_dir / "exp4_nu_dependence.csv", by_nu)
    write_json(results_dir / "exp4_metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    run()
    print("Experiment 4 written to results/exp4_*")
