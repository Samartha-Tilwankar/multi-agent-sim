"""Discrete-event multi-agent microstructure simulation engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .agents import AvellanedaStoikovMM, NaiveMarketMaker
from .hawkes import HawkesProcess


@dataclass
class SimulationMetrics:
    strategy_name: str
    num_events: int
    fills: int
    final_pnl: float
    pnl_std: float
    inventory_var: float
    max_abs_inventory: int
    adverse_selection_bps: float


def run_single_strategy_sim(
    mm: NaiveMarketMaker | AvellanedaStoikovMM,
    strategy_name: str,
    event_times: np.ndarray,
    seed: int = 42,
    informed_prob: float = 0.22,
    momentum_prob: float = 0.18,
    kappa_fill: float = 8.0,
) -> SimulationMetrics:
    """Run a discrete-event simulation with Noise, Momentum, and Informed (toxic) flow."""
    rng = np.random.default_rng(seed)
    n = len(event_times)
    horizon = float(event_times[-1]) if n > 0 else 1.0

    # Latent fundamental value follows a diffusive jump process
    fundamental = 100.0
    mid = 100.0
    prev_mid = 100.0

    inv_hist = np.zeros(n, dtype=np.float64)
    pnl_hist = np.zeros(n, dtype=np.float64)
    fills = 0
    adverse_bps_list: list[float] = []

    for i in range(n):
        t = float(event_times[i])
        dt = (t - float(event_times[i - 1])) if i > 0 else 0.001
        t_norm = min(t / max(horizon, 1e-9), 1.0)

        # Fundamental evolves with diffusion + occasional informed information jumps
        fundamental += rng.normal(0.0, 0.025 * math.sqrt(max(dt, 1e-5)))
        if rng.uniform() < 0.015:
            fundamental += rng.choice([-1.0, 1.0]) * rng.uniform(0.08, 0.20)

        # Observed mid reverts partially toward fundamental
        prev_mid = mid
        mid = 0.85 * mid + 0.15 * fundamental + rng.normal(0.0, 0.004)
        q = mm.quote(mid, t_norm)

        u = rng.uniform()
        if u < informed_prob:
            # Toxic informed trader snipes stale bid/ask relative to fundamental
            if fundamental > q.ask:
                mm.on_fill("SELL", q.ask, q.size)
                fills += 1
                adverse_bps_list.append(((q.ask - fundamental) / fundamental) * 10000.0)
            elif fundamental < q.bid:
                mm.on_fill("BUY", q.bid, q.size)
                fills += 1
                adverse_bps_list.append(((fundamental - q.bid) / fundamental) * 10000.0)
        elif u < informed_prob + momentum_prob:
            # Momentum chaser trades in direction of recent mid move
            mom = mid - prev_mid
            if mom > 0.005:
                delta_a = max(q.ask - mid, 0.0)
                if rng.uniform() < math.exp(-kappa_fill * delta_a):
                    mm.on_fill("SELL", q.ask, q.size)
                    fills += 1
            elif mom < -0.005:
                delta_b = max(mid - q.bid, 0.0)
                if rng.uniform() < math.exp(-kappa_fill * delta_b):
                    mm.on_fill("BUY", q.bid, q.size)
                    fills += 1
        else:
            # Uninformed noise trader arrives symmetrically with intensity exp(-kappa * delta)
            if rng.uniform() < 0.5:
                delta_a = max(q.ask - mid, 0.0)
                if rng.uniform() < math.exp(-kappa_fill * delta_a):
                    mm.on_fill("SELL", q.ask, q.size)
                    fills += 1
            else:
                delta_b = max(mid - q.bid, 0.0)
                if rng.uniform() < math.exp(-kappa_fill * delta_b):
                    mm.on_fill("BUY", q.bid, q.size)
                    fills += 1

        inv_hist[i] = mm.inventory
        pnl_hist[i] = mm.mark_to_market(mid)

    return SimulationMetrics(
        strategy_name=strategy_name,
        num_events=n,
        fills=fills,
        final_pnl=float(pnl_hist[-1]) if n else 0.0,
        pnl_std=float(np.std(np.diff(pnl_hist))) if n > 2 else 0.0,
        inventory_var=float(np.var(inv_hist)) if n else 0.0,
        max_abs_inventory=int(np.max(np.abs(inv_hist))) if n else 0,
        adverse_selection_bps=float(np.mean(adverse_bps_list)) if adverse_bps_list else 0.0,
    )


def compare_market_makers(horizon: float = 2000.0, seed: int = 42) -> tuple[SimulationMetrics, SimulationMetrics]:
    """Compare Naive symmetric quoting vs Avellaneda-Stoikov on identical Hawkes order flow."""
    hawkes = HawkesProcess(mu=2.5, alpha=1.3, beta=2.6)
    event_times = hawkes.simulate(horizon=horizon, seed=seed)

    naive_res = run_single_strategy_sim(
        NaiveMarketMaker(half_spread=0.06, quote_size=10),
        "Naive Symmetric MM",
        event_times,
        seed=seed + 1,
    )
    as_res = run_single_strategy_sim(
        AvellanedaStoikovMM(gamma=0.14, sigma=0.35, kappa=2.5, quote_size=10),
        "Avellaneda-Stoikov MM",
        event_times,
        seed=seed + 1,
    )
    return naive_res, as_res
