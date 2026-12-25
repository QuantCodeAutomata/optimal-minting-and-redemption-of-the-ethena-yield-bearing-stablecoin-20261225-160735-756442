"""Experiment parameters. Table 1, equations and sections refer to Lorig (2026), arXiv:2612.11941v1."""

# --- Model parameters (Table 1) ---
RHO = 0.05  # discount rate, 1/time (Table 1)
CHI = 2.0  # basis mean-reversion speed, 1/time (Table 1)
M = 0.01  # uncrowded long-run basis level (Table 1)
C = 0.02  # basis volatility (Table 1)
Q = 1.0  # funding-rate coefficient (Table 1)
R = 0.04  # staking yield, 1/time (Table 1)
MU = 1e-4  # permanent price-impact coefficient (Table 1)
LAM = 5e-4  # temporary price-impact coefficient lambda (Table 1)
PHI = 0.1  # tracking-error penalty (Table 1)
BETA = 5e-5  # crowding coefficient, basis per unit position (Table 1)
NU = 1.0  # natural drift of the target position, units/time (Table 1)
DELTA = 0.5  # sensitivity of investor flows to the funding basis (Table 1)
SIGMA = 5.0  # target-position volatility, units/sqrt(time) (Table 1)
ETA = 0.0  # correlation of the Brownian motions W and B (Table 1)

# --- Coefficient solver (Remark 3) ---
NEWTON_XTOL = 1e-13  # relative step tolerance of the Newton-type solver (not specified in the paper)
RESIDUAL_TOL = 1e-9  # largest accepted absolute equation residual (not specified in the paper)
FIXED_POINT_TOL = 1e-13  # convergence tolerance for alpha_2 in eq. 18 (not specified in the paper)
FIXED_POINT_MAX_ITER = 500  # iteration cap for eq. 18 (not specified in the paper)
FIXED_POINT_DAMPING = 1.0  # weight of the new iterate in eq. 18 (not specified in the paper)

# --- Experiment 1: coefficients and root survey ---
MULTISTART_SEED = 0  # seed of the random starting points (not specified in the paper)
MULTISTART_TRIALS = 4000  # number of random starting points per form of eq. 18 (not specified in the paper)
MULTISTART_LOG10_SCALE = (-4.0, 4.0)  # range of the starting-point magnitudes, log10 (not specified in the paper)

# --- Experiment 2: simulation (Section 5) ---
INITIAL_BASIS = 0.01  # D_0 (Section 5)
INITIAL_POSITION = 90.0  # N_0, units (Section 5)
INITIAL_TARGET = 100.0  # Z_0, units (Section 5)
INITIAL_WEALTH = 0.0  # X_0 (Section 5)
DT = 1e-3  # Euler-Maruyama time step (Section 5)
HORIZON = 1.0  # simulation horizon T (Section 5)
ETH_PRICE = 1.0  # fixed ETH price S used to normalise the P&L (Figure 1)
N_REPLICATIONS = 100  # independent Monte Carlo replications (Section 5)
SINGLE_PATH_SEED = 42  # seed of the path shown in Figure 1 (not specified in the paper)
MC_SEED = 2026  # seed of the replications (not specified in the paper)
GAP_CLOSED_FRACTION = 0.1  # gap counts as closed below this share of |N_0 - Z_0| (not specified in the paper)

# --- Experiment 3: stationary distribution (Section 5.1) ---
SIGMA_LEVELS = (1.0, 2.0, 3.0)  # Mahalanobis radii of the ellipses (Figure 2)
ELLIPSE_POINTS = 361  # points per plotted ellipse (not specified in the paper)

# --- Experiment 4: decoupled case (Section 3) ---
NU_GRID = (0.0, 0.5, 1.0)  # values of nu for the independence check (not specified in the paper)
CROSS_CHECK_RTOL = 1e-8  # relative agreement required between both solutions (not specified in the paper)

# --- Values reported in the paper, stored as (value, half unit of the last printed digit) ---
PAPER_GAMMA_N = (-14.11, 0.005)  # Section 5
PAPER_GAMMA_D = (185.90, 0.005)  # Section 5
PAPER_GAMMA_Z = (14.11, 0.005)  # Section 5
PAPER_GAMMA_0 = (2.67, 0.005)  # Section 5
PAPER_GAMMA_N_TILDE = (0.002, 0.0005)  # gamma_N + gamma_Z (Section 4)
PAPER_D_STAR = (-2.0, 0.0)  # eq. 30
PAPER_N_STAR = (40200.0, 0.0)  # Section 4
PAPER_N_MAX = (200.0, 0.0)  # m / beta (Section 4)
PAPER_MU_GAMMA_D = (0.019, 0.0005)  # Section 5
PAPER_CROWDED_BASIS = (0.0055, 0.00005)  # m - beta N_t (Section 5)
PAPER_PNL_MEAN = (0.046, 0.0005)  # mean of X_T / (S N_T) (Section 5)
PAPER_PNL_STD = (0.008, 0.0005)  # standard deviation of X_T / (S N_T) (Section 5)
PAPER_EIGENVALUES = ((-14.13, 0.005), (-2.00, 0.005), (-2.5e-5, 0.05e-5))  # Section 5.1
PAPER_SIGMA_N = (706.93, 0.005)  # Section 5.1
PAPER_SIGMA_D = (0.0367, 0.00005)  # Section 5.1
PAPER_SIGMA_Z = (707.28, 0.005)  # Section 5.1
PAPER_CORR_ND = (-0.962, 0.0005)  # Section 5.1
PAPER_CORR_DZ = (-0.962, 0.0005)  # Section 5.1
PAPER_CORR_NZ = (0.9999991, 0.00000005)  # Section 5.1
PAPER_SIGMA_E = (1.01, 0.005)  # Section 5.1
PAPER_CORR_ED = (0.36, 0.005)  # Figure 2 caption
PAPER_BETA_SIGMA_N = (0.035, 0.0005)  # beta * sigma_N (Section 5.1)

# --- Independent check of HJB eq. 6 (Experiment 1) ---
HJB_CHECK_STATES = 1000  # number of random states (not specified in the paper)
HJB_CHECK_RANGE_D = 1.0  # states drawn uniformly on [-range, range] for d (not specified in the paper)
HJB_CHECK_RANGE_NZ = 200.0  # same for n and z, units (not specified in the paper)
HJB_CHECK_SEED = 1  # seed of the random states (not specified in the paper)

# --- Further values reported in the paper ---
PAPER_N_POSITIVE = (100.0, 0.0)  # replications with positive terminal P&L (Section 5)
PAPER_SLOW_TIMESCALE = (40000.0, 500.0)  # 1 / |smallest eigenvalue|, "roughly 40,000" (Section 5.1)
PAPER_FIG1_END_D = (0.007, 0.0005)  # basis at t = 1, read off Figure 1
PAPER_FIG1_END_N = (98.2, 0.05)  # position at t = 1, read off Figure 1
PAPER_FIG1_END_Z = (97.0, 0.05)  # target at t = 1, read off Figure 1
PAPER_FIG1_END_PNL = (0.044, 0.0005)  # X / (S N) at t = 1, read off Figure 1
FIG1_RANGE_QUANTILES = (0.025, 0.975)  # replication range Figure 1 readings are checked against (not specified in the paper)
