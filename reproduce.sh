#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest
python -m exp.exp1_coefficients
python -m exp.exp2_simulation
python -m exp.exp3_stationary
python -m exp.exp4_decoupled
