"""Ogata's thinning algorithm for self-exciting Hawkes order arrival processes."""

from __future__ import annotations

import math
import numpy as np


class HawkesProcess:
    """Univariate exponential Hawkes process: λ(t) = μ + Σ α * exp(-β * (t - t_i)).

    Requires branching ratio α / β < 1 for stationarity.
    """

    def __init__(self, mu: float = 2.0, alpha: float = 1.2, beta: float = 2.5) -> None:
        if alpha >= beta:
            raise ValueError("Hawkes process requires branching ratio alpha/beta < 1")
        self.mu = float(mu)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def simulate(self, horizon: float, seed: int = 42) -> np.ndarray:
        """Return sorted event timestamps in [0, horizon] via Ogata's thinning."""
        rng = np.random.default_rng(seed)
        events: list[float] = []
        t = 0.0
        lam_star = self.mu

        while t < horizon:
            u = rng.uniform()
            dt = -math.log(max(u, 1e-15)) / max(lam_star, 1e-12)
            t += dt
            if t >= horizon:
                break

            # Decay excitation since previous step
            lam_t = self.mu + (lam_star - self.mu) * math.exp(-self.beta * dt)
            if rng.uniform() * lam_star <= lam_t:
                events.append(t)
                lam_star = lam_t + self.alpha
            else:
                lam_star = lam_t

        return np.array(events, dtype=np.float64)
