"""Unit tests for Hawkes clustering, Avellaneda-Stoikov skewing, and variance reduction."""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from microstructure_sim import AvellanedaStoikovMM, HawkesProcess, compare_market_makers


def test_hawkes_self_excitation_exceeds_baseline() -> None:
    hp = HawkesProcess(mu=2.0, alpha=1.2, beta=2.4)
    events = hp.simulate(horizon=500.0, seed=11)
    empirical_rate = len(events) / 500.0
    # Stationary expected rate = mu / (1 - alpha/beta) = 2.0 / 0.5 = 4.0
    assert empirical_rate > 3.0, f"Expected self-excited rate > 3.0, got {empirical_rate}"
    assert np.all(np.diff(events) > 0.0)


def test_avellaneda_stoikov_inventory_skew_direction() -> None:
    mm = AvellanedaStoikovMM(gamma=0.15, sigma=0.4, kappa=2.0)
    mm.inventory = 20  # Long inventory -> reservation price must skew BELOW mid to encourage sells
    r_long = mm.reservation_price(100.0, t_norm=0.2)
    assert r_long < 100.0

    mm.inventory = -20  # Short inventory -> reservation price must skew ABOVE mid to encourage buys
    r_short = mm.reservation_price(100.0, t_norm=0.2)
    assert r_short > 100.0


def test_avellaneda_stoikov_reduces_inventory_variance() -> None:
    naive, as_mm = compare_market_makers(horizon=2000.0, seed=42)
    assert as_mm.inventory_var < naive.inventory_var * 0.65, (
        f"Expected >35% inventory variance reduction, got Naive={naive.inventory_var:.1f}, AS={as_mm.inventory_var:.1f}"
    )


if __name__ == "__main__":
    test_hawkes_self_excitation_exceeds_baseline()
    test_avellaneda_stoikov_inventory_skew_direction()
    test_avellaneda_stoikov_reduces_inventory_variance()
    print("ALL MICROSTRUCTURE SIMULATOR TESTS PASSED")
