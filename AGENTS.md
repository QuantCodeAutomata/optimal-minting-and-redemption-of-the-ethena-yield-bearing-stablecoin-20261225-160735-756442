# Guide for coding agents and contributors

## What this implements

Replication of M. Lorig, *Optimal Minting and Redemption of the Ethena Yield-Bearing
Stablecoin*, arXiv:2612.11941v1: the coefficient system of Section 3, the simulation of
Section 5 and the stationary analysis of Section 5.1.

## Layout

- `src/`: library modules (`hjb`, `simulation`, `stationary`, `reporting`, `config`).
- `data/generate_synthetic.py`: the only source of random input (Brownian increments).
- `exp/`: one script per experiment, each with `run(results_dir)`.
- `tests/`: pytest unit tests and integration tests of the experiments.
- `results/`: aggregate tables, metrics, figures and `RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
python -m pytest                       # all tests
python -m pytest -m "not market_data"  # same set: no test needs market data
python -m exp.exp1_coefficients
python -m exp.exp2_simulation
python -m exp.exp3_stationary
python -m exp.exp4_decoupled
```

The experiment commands already run the paper's full configuration.

## Conventions

- Parameters live only in `src/config.py`, each with a comment on its source.
- Random input comes only from `data/`. The project uses no market data and no API keys.
- Tests write to temporary directories, never to `results/`.
- `printed_eq18=True` in `src/hjb.py` evaluates eq. 18 as printed (see
  `results/RESULTS.md`). `hjb_residual` checks any coefficient vector against eq. 6 without
  using the monomial equations.
- Rerunning an experiment overwrites its files in `results/`. The numbers and verdicts in
  `results/RESULTS.md` are written by hand and must be checked against the new files.
