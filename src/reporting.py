"""Comparison with the values reported in the paper and result files."""

import csv
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def verdict(computed: float, paper: float, half_unit: float) -> str:
    """Classify a computed value against a reported one.

    Reproduced: same to the printed precision, or within 10% with the same sign.
    Not reproduced: opposite sign or more than 50% away. Otherwise partially reproduced.
    """
    difference = abs(computed - paper)
    if difference <= half_unit:
        return "reproduced"
    if computed * paper <= 0.0 or difference > 0.5 * abs(paper):
        return "not reproduced"
    return "reproduced" if difference <= 0.1 * abs(paper) else "partially reproduced"


def comparison_row(metric: str, reported: tuple[float, float], computed: float) -> dict[str, object]:
    """One row of a paper-versus-computed table; ``reported`` is (value, half unit)."""
    paper, half_unit = reported
    return {
        "metric": metric,
        "paper": paper,
        "computed": computed,
        "relative_difference": (computed - paper) / abs(paper),
        "verdict": verdict(computed, paper, half_unit),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows with identical keys."""
    if not rows:
        raise ValueError(f"no rows for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict) -> None:
    """Write a JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
