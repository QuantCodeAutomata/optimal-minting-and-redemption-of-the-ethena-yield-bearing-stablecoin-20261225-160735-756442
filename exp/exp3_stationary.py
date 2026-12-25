"""Experiment 3: stationary distribution of the closed-loop system (Section 5.1, Figure 2)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.hjb import equilibrium, feedback_gains, solve_coefficients, table1_params
from src.reporting import RESULTS_DIR, comparison_row, write_csv, write_json
from src.stationary import (
    drift_matrix, mahalanobis_ellipse, marginal_covariance, noise_matrix,
    stationary_covariance, stationary_statistics,
)

PANELS = (
    ("N_D", r"$N-N^*$", r"$D-D^*$"),
    ("D_Z", r"$D-D^*$", r"$Z-Z^*$"),
    ("E_D", r"$E-E^*$", r"$D-D^*$"),
)


def plot_figure2(covariance: np.ndarray, target: Path) -> None:
    """Shaded 1, 2 and 3 sigma ellipses of the three marginals."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, (name, x_label, y_label) in zip(axes, PANELS):
        sub = marginal_covariance(covariance, name)
        levels = sorted(config.SIGMA_LEVELS, reverse=True)
        for level, shade in zip(levels, plt.cm.Blues(np.linspace(0.3, 0.8, len(levels)))):
            x, y = mahalanobis_ellipse(sub, level, config.ELLIPSE_POINTS)
            axis.fill(x, y, color=shade, label=rf"${level:g}\sigma$")
        axis.plot(0.0, 0.0, "kx", label="mean")
        axis.set(xlabel=x_label, ylabel=y_label, title=f"({x_label}, {y_label})")
        axis.legend()
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)


def run(results_dir: Path = RESULTS_DIR) -> dict[str, object]:
    """Stability, Lyapunov covariance, comparison with the paper and Figure 2."""
    p = table1_params()
    gains = feedback_gains(solve_coefficients(p), p)
    a, c = drift_matrix(gains, p), noise_matrix(p)
    eigenvalues = np.linalg.eigvals(a)
    if np.any(np.abs(eigenvalues.imag) > 0.0):
        raise RuntimeError(f"expected real eigenvalues, got {eigenvalues}")
    eigenvalues = np.sort(eigenvalues.real)
    covariance = stationary_covariance(a, c, p.eta)
    stats = stationary_statistics(covariance, p)
    slow_timescale = float(1.0 / np.abs(eigenvalues).min())

    rows = [comparison_row(f"eigenvalue_{i + 1}", reported, float(value))
            for i, (reported, value) in enumerate(zip(config.PAPER_EIGENVALUES, eigenvalues))]
    reported_statistics = {
        "sigma_N": config.PAPER_SIGMA_N, "sigma_D": config.PAPER_SIGMA_D,
        "sigma_Z": config.PAPER_SIGMA_Z, "corr_ND": config.PAPER_CORR_ND,
        "corr_DZ": config.PAPER_CORR_DZ, "corr_NZ": config.PAPER_CORR_NZ,
        "sigma_E": config.PAPER_SIGMA_E, "corr_ED": config.PAPER_CORR_ED,
        "beta_sigma_N": config.PAPER_BETA_SIGMA_N,
    }
    rows += [comparison_row(name, reported, stats[name])
             for name, reported in reported_statistics.items()]
    rows.append(comparison_row("slow_timescale", config.PAPER_SLOW_TIMESCALE, slow_timescale))

    residual = a @ covariance + covariance @ a.T + c @ c.T
    metrics = {
        "drift_matrix": a.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "asymptotically_stable": bool(eigenvalues.max() < 0.0),
        "slow_timescale": slow_timescale,
        "covariance_order": ["N", "D", "Z"],
        "covariance": covariance.tolist(),
        "max_lyapunov_residual": float(np.max(np.abs(residual))),
        "statistics": stats,
        "sigma_N_over_sigma_E": stats["sigma_N"] / stats["sigma_E"],
        "equilibrium": equilibrium(gains, p)._asdict(),
    }
    write_csv(results_dir / "exp3_comparison.csv", rows)
    write_json(results_dir / "exp3_metrics.json", metrics)
    plot_figure2(covariance, results_dir / "figure2_stationary.png")
    return metrics


if __name__ == "__main__":
    run()
    print("Experiment 3 written to results/exp3_* and results/figure2_stationary.png")
