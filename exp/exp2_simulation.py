"""Experiment 2: closed-loop paths (Figure 1) and Monte Carlo statistics of the P&L."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from data.generate_synthetic import brownian_increments
from src import config
from src.hjb import Gains, ModelParams, feedback_gains, solve_coefficients, table1_params
from src.reporting import RESULTS_DIR, comparison_row, verdict, write_csv, write_json
from src.simulation import (
    Paths, normalized_pnl, path_diagnostics, pnl_decomposition, pnl_statistics,
    simulate_closed_loop,
)


def simulate(
    gains: Gains, p: ModelParams, n_paths: int, seed: int, post_update_position: bool = False
) -> tuple[Paths, np.ndarray]:
    """Simulate ``n_paths`` replications from the Section 5 initial state; return paths and dW."""
    n_steps = round(config.HORIZON / config.DT)
    dw, db = brownian_increments(n_steps, config.DT, n_paths, p.eta, seed)
    initial = (config.INITIAL_BASIS, config.INITIAL_POSITION, config.INITIAL_TARGET,
               config.INITIAL_WEALTH)
    return simulate_closed_loop(gains, p, initial, dw, db, config.DT, post_update_position), dw


def plot_figure1(paths: Paths, target: Path) -> None:
    """Three panels of Figure 1 for the first path."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(paths.t, paths.d[:, 0], label=r"controlled $D^{\gamma^*}$", lw=1.0)
    axes[0].plot(paths.t, paths.d_uncontrolled[:, 0], "--", label=r"uncontrolled $D^0$", lw=1.0)
    axes[0].set(title="Basis", ylabel="D")
    axes[1].plot(paths.t, paths.n[:, 0], label=r"position $N^{\gamma^*}$", lw=1.2)
    axes[1].plot(paths.t, paths.z[:, 0], "--", label=r"target $Z$", lw=1.0)
    axes[1].set(title="Position and target", ylabel="units of ETH")
    axes[2].plot(paths.t, normalized_pnl(paths, config.ETH_PRICE)[:, 0],
                 label=r"$X/(SN)$, $S=1$", lw=1.2)
    axes[2].set(title="Normalised P&L", ylabel=r"$X_t/(S N_t)$")
    for axis in axes:
        axis.set_xlabel("t")
        axis.legend()
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)


def plot_terminal_pnl(terminal: np.ndarray, target: Path) -> None:
    """Histogram of the terminal normalised P&L over the replications."""
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.hist(terminal, bins=20, label=f"{terminal.size} replications")
    axis.axvline(terminal.mean(), color="black", label=f"mean {terminal.mean():.4f}")
    axis.axvline(config.PAPER_PNL_MEAN[0], color="red", ls="--", label="paper mean")
    axis.set(title="Terminal normalised P&L", xlabel=r"$X_T/(S N_T)$", ylabel="replications")
    axis.legend()
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)


def figure1_rows(single: Paths, replications: Paths) -> list[dict[str, object]]:
    """Values read off Figure 1 at t = T against the range across replications."""
    series = {
        "D": (config.PAPER_FIG1_END_D, single.d, replications.d),
        "N": (config.PAPER_FIG1_END_N, single.n, replications.n),
        "Z": (config.PAPER_FIG1_END_Z, single.z, replications.z),
        "X_over_SN": (config.PAPER_FIG1_END_PNL, normalized_pnl(single, config.ETH_PRICE),
                      normalized_pnl(replications, config.ETH_PRICE)),
    }
    rows = []
    for name, (reported, one, many) in series.items():
        paper = reported[0]
        low, high = np.quantile(many[-1], config.FIG1_RANGE_QUANTILES)
        rows.append({
            "quantity": name, "paper_figure1": paper, "single_path": float(one[-1, 0]),
            "verdict": verdict(float(one[-1, 0]), *reported),
            "range_low": float(low), "range_high": float(high),
            "paper_inside_range": bool(low <= paper <= high),
        })
    return rows


def run(results_dir: Path = RESULTS_DIR) -> dict[str, object]:
    """Simulate, plot, compare with the paper and write the result files."""
    p = table1_params()
    gains = feedback_gains(solve_coefficients(p), p)
    single, _ = simulate(gains, p, 1, config.SINGLE_PATH_SEED)
    paths, dw = simulate(gains, p, config.N_REPLICATIONS, config.MC_SEED)
    terminal = normalized_pnl(paths, config.ETH_PRICE)[-1]
    stats = pnl_statistics(terminal)
    diagnostics = path_diagnostics(paths, p, config.GAP_CLOSED_FRACTION)
    shifted, _ = simulate(gains, p, config.N_REPLICATIONS, config.MC_SEED, post_update_position=True)
    shifted_stats = pnl_statistics(normalized_pnl(shifted, config.ETH_PRICE)[-1])

    rows = [
        comparison_row("mean_X_T_over_SN_T", config.PAPER_PNL_MEAN, stats["mean"]),
        comparison_row("std_X_T_over_SN_T", config.PAPER_PNL_STD, stats["std"]),
        comparison_row("positive_replications", config.PAPER_N_POSITIVE, float(stats["n_positive"])),
        comparison_row("crowded_level_m_minus_beta_N", config.PAPER_CROWDED_BASIS,
                       diagnostics["mean_crowded_level"]),
    ]
    metrics = {
        "single_path_seed": config.SINGLE_PATH_SEED,
        "monte_carlo_seed": config.MC_SEED,
        "statistics": stats,
        "standard_error_of_mean": stats["std"] / np.sqrt(stats["n_replications"]),
        "diagnostics": diagnostics,
        "pnl_decomposition": pnl_decomposition(paths, gains, p, dw, config.ETH_PRICE),
        "post_update_position_statistics": shifted_stats,
    }
    write_csv(results_dir / "exp2_comparison.csv", rows)
    write_csv(results_dir / "exp2_figure1_values.csv", figure1_rows(single, paths))
    write_json(results_dir / "exp2_metrics.json", metrics)
    plot_figure1(single, results_dir / "figure1_paths.png")
    plot_terminal_pnl(terminal, results_dir / "exp2_terminal_pnl.png")
    return metrics


if __name__ == "__main__":
    run()
    print("Experiment 2 written to results/exp2_* and results/figure1_paths.png")
