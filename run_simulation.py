"""Head-to-head comparison: Avellaneda-Stoikov vs Naive Symmetric Market Making."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from microstructure_sim import compare_market_makers


def main() -> None:
    naive, as_mm = compare_market_makers(horizon=2500.0, seed=42)
    for m in (naive, as_mm):
        print(
            f"{m.strategy_name:24s} | Events={m.num_events:6d} | Fills={m.fills:5d} | "
            f"Final PnL=${m.final_pnl:8.2f} | InvVar={m.inventory_var:9.1f} | "
            f"Max|Q|={m.max_abs_inventory:4d} | AdvSel={m.adverse_selection_bps:+.2f} bps"
        )
    if naive.inventory_var > 0:
        var_red = (1.0 - as_mm.inventory_var / naive.inventory_var) * 100.0
        print(f"\nInventory Variance Reduction (Avellaneda-Stoikov vs Naive): {var_red:.1f}%")


if __name__ == "__main__":
    main()
