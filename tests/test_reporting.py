from pathlib import Path

import pytest

from src.reporting import comparison_row, verdict, write_csv


@pytest.mark.parametrize("computed, expected", [
    (10.004, "reproduced"),
    (10.9, "reproduced"),
    (13.0, "partially reproduced"),
    (16.0, "not reproduced"),
    (-10.0, "not reproduced"),
])
def test_verdict_thresholds(computed: float, expected: str) -> None:
    assert verdict(computed, 10.0, 0.005) == expected


def test_comparison_row_reports_relative_difference() -> None:
    row = comparison_row("x", (-2.0, 0.0), -2.1)
    assert row["relative_difference"] == pytest.approx(-0.05)


def test_empty_table_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_csv(tmp_path / "empty.csv", [])
