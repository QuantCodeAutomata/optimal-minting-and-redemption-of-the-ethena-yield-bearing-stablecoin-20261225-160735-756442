"""Brownian increments driving the basis (W) and the target position (B)."""

import numpy as np


def brownian_increments(
    n_steps: int, dt: float, n_paths: int, eta: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (dW, dB), each of shape (n_steps, n_paths), with corr(dW, dB) = eta.

    Every path draws from its own stream spawned from ``seed``, so path i does not
    change when more paths are requested.
    """
    if n_steps < 1 or n_paths < 1 or dt <= 0.0 or not -1.0 <= eta <= 1.0:
        raise ValueError("need n_steps, n_paths >= 1, dt > 0 and |eta| <= 1")
    dw = np.empty((n_steps, n_paths))
    db = np.empty((n_steps, n_paths))
    for path, child in enumerate(np.random.SeedSequence(seed).spawn(n_paths)):
        shocks = np.random.default_rng(child).standard_normal((n_steps, 2))
        dw[:, path] = shocks[:, 0]
        db[:, path] = eta * shocks[:, 0] + np.sqrt(1.0 - eta**2) * shocks[:, 1]
    return np.sqrt(dt) * dw, np.sqrt(dt) * db
