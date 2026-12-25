# Optimal Minting and Redemption of the Ethena Yield-Bearing Stablecoin

Replication of Matthew Lorig, *Optimal Minting and Redemption of the Ethena Yield-Bearing
Stablecoin*, arXiv:2612.11941v1 [q-fin.MF], 2026.

The paper studies a linear-quadratic stochastic control problem for a delta-neutral
stablecoin protocol whose own position compresses the funding basis (crowding) and whose
investor flows respond to that basis. This repository solves the ten-coefficient system of
the quadratic value function, simulates the optimally controlled state and analyses its
stationary distribution. No market data is involved: inputs are the parameters of Table 1.

Findings, deviations and items not reproduced are in
[results/RESULTS.md](results/RESULTS.md).

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
```

## Usage

Run from the repository root.

```bash
python -m pytest                    # tests
python -m exp.exp1_coefficients     # coefficient system and feedback coefficients
python -m exp.exp2_simulation       # simulation, Monte Carlo P&L, Figure 1
python -m exp.exp3_stationary       # stationary distribution, Figure 2
python -m exp.exp4_decoupled        # decoupled case delta = 0
./reproduce.sh                      # all of the above
```

Each experiment runs the paper's full configuration and writes its tables and figures to
`results/`.

## Layout

| Path | Content |
|---|---|
| `src/hjb.py` | coefficient equations, solvers, feedback gains, equilibrium, HJB check |
| `src/simulation.py` | Euler-Maruyama scheme and path statistics |
| `src/stationary.py` | drift matrix, Lyapunov covariance, Mahalanobis ellipses |
| `src/reporting.py` | verdicts and result files |
| `src/config.py` | all parameters |
| `data/generate_synthetic.py` | Brownian increments |
| `exp/` | the four experiments |
| `tests/` | unit and integration tests |
| `results/` | tables, metrics, figures and the report |
