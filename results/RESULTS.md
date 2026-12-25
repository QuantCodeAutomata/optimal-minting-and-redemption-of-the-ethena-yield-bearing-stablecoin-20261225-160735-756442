# Results

**Paper:** Matthew Lorig, *Optimal Minting and Redemption of the Ethena Yield-Bearing
Stablecoin*, arXiv:2612.11941v1 [q-fin.MF], 2026.

The experiments use the parameters of Table 1 and simulated Brownian increments; no market
data is involved.

Verdicts: *reproduced* means equal to the paper's value up to its printed rounding or within
10 % of it with the same sign; *not reproduced* means a sign change or a difference above
50 %; *partially reproduced* covers the rest.

## Numerical solution of the ten-coefficient HJB cascade and optimal feedback coefficients under Table 1 parameters

The ten monomial equations (eqs. 13, 16, 18, 21, 22, 24-28) are solved jointly with a
Newton-type method, started from the δ = 0 cascade (Remark 3). Source files:
`exp1_comparison.csv`, `exp1_metrics.json`, `exp1_eq18_forms.csv`, `exp1_roots.csv`.

| Quantity | Paper | Computed | Verdict |
|---|---|---|---|
| γ_N | -14.11 | -14.1113 | reproduced |
| γ_D | 185.90 | 185.9027 | reproduced |
| γ_Z | 14.11 | 14.1136 | reproduced |
| γ_0 | 2.67 | 2.6730 | reproduced |
| γ_N + γ_Z | 0.002 | 0.00231 | reproduced (rounding of the paper's number) |
| D* | -2 | -2 | reproduced |
| N* | 40,200 | 40,200 | reproduced |
| N_max = m/β | 200 | 200 | reproduced |
| μ γ_D | 0.019 | 0.01859 | reproduced |

- α_1 = -0.007096 < 0, so the value function is concave in n. N* exceeds N_max.
- Z* from eq. 31 is 40,219.57 and E* = N* - Z* = -19.57. The paper gives neither number.
- The largest residual of the ten equations is 3.6e-15. The largest residual of HJB eq. 6,
  evaluated directly at random states, is 1.0e-11.
- Of the two real roots of the scalar quadratic in α_8 at the solved γ_N and γ_D
  (Remark 3), one gives γ_Z > 0: α_8 = -0.008070.
- A search from random starting points finds five real roots of the coupled block; one
  satisfies α_1 < 0, γ_N < 0 and γ_Z > 0.

## Closed-loop Euler-Maruyama simulation of the optimal state paths and Monte Carlo P&L statistics (Figure 1)

The state (D, N, Z, X) is simulated on [0, 1] with dt = 0.001 from (0.01, 90, 100, 0),
together with the uncontrolled basis D0 driven by the same W. There are 100 replications.
Source files: `exp2_comparison.csv`, `exp2_metrics.json`, `exp2_figure1_values.csv`,
`figure1_paths.png`, `exp2_terminal_pnl.png`.

| Quantity | Paper | Computed | Verdict |
|---|---|---|---|
| mean of X_T/(S N_T) | 0.046 | 0.04638 | reproduced |
| standard deviation of X_T/(S N_T) | 0.008 | 0.00758 | reproduced |
| replications with positive P&L | 100 of 100 | 100 of 100 | reproduced |
| crowded level m - β N_t | 0.0055 | 0.00500 (time average) | reproduced |

Values at t = 1 of one path, compared with the path drawn in Figure 1:

| Quantity | Figure 1 | Computed path | 2.5 %-97.5 % range over replications | Verdict |
|---|---|---|---|---|
| D | 0.007 | -0.0013 | -0.018 to 0.028 | not reproduced |
| N | 98.2 | 106.2 | 94.5 to 111.7 | reproduced |
| Z | 97.0 | 106.7 | 94.0 to 111.9 | partially reproduced |
| X/(S N) | 0.044 | 0.0442 | 0.034 to 0.061 | reproduced |

The paper does not give its random draws. All four Figure 1 readings lie inside the range
obtained across replications.

Qualitative statements:

- The initial gap of 10 units falls below 1 unit after 0.14 time units on average. From then
  on the root-mean-square tracking error is 0.93 units and the largest is 3.40.
- The controlled and uncontrolled basis are nearly indistinguishable: their root-mean-square
  difference is 0.00053, against a within-path standard deviation of 0.0061 for D.
- The time average of D is 0.0067 (D0: 0.0071), above the crowded level of 0.0050. The paths
  start at D_0 = 0.01, above that level.
- Contributions to the mean terminal P&L: staking yield 0.0395, funding carry 0.0197,
  basis-reversion level (-χ m) -0.0197, crowding term 0.0099, permanent impact 0.0011,
  temporary impact -0.0045, noise 0.0005.

## Stationary distribution of the closed-loop system: eigenvalue stability, Lyapunov covariance, and Gaussian marginal ellipses (Section 5.1, Figure 2)

The drift matrix A of the deviations (N - N*, D - D*, Z - Z*) and the Lyapunov equation
(eq. 32) give the stationary covariance. Source files: `exp3_comparison.csv`,
`exp3_metrics.json`, `figure2_stationary.png`.

| Quantity | Paper | Computed | Verdict |
|---|---|---|---|
| eigenvalue 1 | -14.13 | -14.1313 | reproduced |
| eigenvalue 2 | -2.00 | -1.9985 | reproduced |
| eigenvalue 3 | -2.5e-5 | -2.4987e-5 | reproduced |
| σ_N | 706.93 | 706.928 | reproduced |
| σ_D | 0.0367 | 0.036732 | reproduced |
| σ_Z | 707.28 | 707.278 | reproduced |
| Corr(N, D) | -0.962 | -0.96225 | reproduced |
| Corr(D, Z) | -0.962 | -0.96229 | reproduced |
| Corr(N, Z) | 0.9999991 | 0.9999991 | reproduced |
| σ_E (E = N - Z) | 1.01 | 1.0115 | reproduced |
| Corr(E, D) | 0.36 | 0.3647 | reproduced |
| β σ_N | 0.035 | 0.03535 | reproduced |
| slow time scale | about 40,000 | 40,020 | reproduced |

All eigenvalues are negative, so the system is asymptotically stable. σ_N/σ_E is 699.
Figure 2 is redrawn as 1σ, 2σ and 3σ Mahalanobis ellipses built with the pseudo-inverse.

## Verification of the strictly hierarchical closed-form cascade in the decoupled case delta = 0 and independence of feedback coefficients from nu

For δ = 0 the blocks are solved in sequence (fixed point for α_2, a 2×2 system, eq. 27, a
3×3 system, eq. 28) and compared with a joint Newton solve of all ten equations that does not
start from the sequential solution. Source files: `exp4_cross_validation.csv`,
`exp4_nu_dependence.csv`, `exp4_metrics.json`. The paper gives no numbers for this case.

| Claim | Result | Verdict |
|---|---|---|
| hierarchical and joint solutions agree | largest relative difference 4.1e-14 over ν ∈ {0, 0.5, 1} and β = 0 | reproduced |
| γ_N, γ_D, γ_Z independent of ν | spread across ν is 0 (δ = 0 and δ = 0.5) | reproduced |
| γ_0 depends on ν | γ_0 rises by 1.00 from ν = 0 to ν = 1 | reproduced |

With δ = 0 and ν = 1, α_8 = -0.00807. With β = 0 and δ = 0 the gains are γ_N = -14.117,
γ_D = 185.455, γ_Z = 14.117 and γ_0 = 2.680.

## Deviations from the paper

- **Eq. 18.** Collecting the n·d terms of the reduced HJB (eq. 8) gives
  (ρ+χ) α_2 = (q+χ) + γ_N (α_2 - 2μ α_5) - 2χβ α_5 + δ α_3. The printed eq. 18 has γ_N
  without the factor (α_2 - 2μ α_5). The factored form is used: it satisfies HJB eq. 6 and
  gives the coefficients of Section 5. The printed form solves its own system, but the two
  roots found with α_1 < 0, γ_N < 0 and γ_Z > 0 have γ_D of -7412 and -19844, not 185.9
  (`exp1_roots.csv`). The first of them gives γ_N = -14.07, γ_Z = 14.56 and γ_0 = -7.47,
  with a residual of 2.3e4 in eq. 6 (`exp1_eq18_forms.csv`).
- **Symbol κ.** Eqs. 20-26 and 28 write κ, which is not a model parameter, where χ is meant.
  χ is used.
- **Root choice.** The solution is the root with α_1 < 0, γ_N < 0 and γ_Z > 0, the signs of
  Section 5.
- **Solver settings.** The paper does not specify the Newton starting point, tolerances or
  the fixed-point scheme for eq. 18. The fixed point is iterated with α_2 moved to the left
  side, α_2 = (q+χ - 2α_5(μγ_N + χβ)) / (ρ+χ - γ_N).
- **Time stepping.** The paper does not specify which position enters the crowding drift
  within an Euler step. The position at the start of the step is used; using the updated one
  changes the mean P&L from 0.046384 to 0.046382.
- **Random draws.** The paper does not specify seeds. Seed 42 is used for the single path and
  2026 for the replications.

## Not reproduced

- The path drawn in Figure 1 is not reproduced point by point, because its random draws are
  not published.
- The statement that eq. 18 reduces to the fixed-point equation of Lorig (2026) when δ = 0
  and β = 0 is not checked against that equation, which this paper does not print.
