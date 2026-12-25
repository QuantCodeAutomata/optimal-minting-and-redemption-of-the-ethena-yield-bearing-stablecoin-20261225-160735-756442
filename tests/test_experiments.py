"""Integration tests of the experiment workflows, writing to a temporary directory."""

import csv
from pathlib import Path

from exp import exp1_coefficients, exp2_simulation, exp3_stationary, exp4_decoupled


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _verdicts(path: Path) -> dict[str, str]:
    return {row["metric"]: row["verdict"] for row in _rows(path)}


def test_exp1_reproduces_coefficients(tmp_path: Path) -> None:
    metrics = exp1_coefficients.run(tmp_path)
    assert set(_verdicts(tmp_path / "exp1_comparison.csv").values()) == {"reproduced"}
    assert metrics["concave_in_n"] and metrics["N_star_exceeds_N_max"]
    assert (tmp_path / "exp1_roots.csv").exists()
    assert (tmp_path / "exp1_eq18_forms.csv").exists()


def test_exp2_pnl_is_positive_in_every_replication(tmp_path: Path) -> None:
    metrics = exp2_simulation.run(tmp_path)
    stats = metrics["statistics"]
    assert stats["n_positive"] == stats["n_replications"] == 100
    assert 0.03 < stats["mean"] < 0.06
    assert (tmp_path / "figure1_paths.png").stat().st_size > 0


def test_exp3_system_is_stable(tmp_path: Path) -> None:
    metrics = exp3_stationary.run(tmp_path)
    assert metrics["asymptotically_stable"]
    assert set(_verdicts(tmp_path / "exp3_comparison.csv").values()) == {"reproduced"}
    assert (tmp_path / "figure2_stationary.png").stat().st_size > 0


def test_exp4_methods_agree_and_only_gamma0_varies(tmp_path: Path) -> None:
    metrics = exp4_decoupled.run(tmp_path)
    assert metrics["methods_agree"]
    for spread in metrics["spread_across_nu"].values():
        assert spread["gamma_n"] == spread["gamma_d"] == spread["gamma_z"] == 0.0
        assert spread["gamma_0"] > 0.5
