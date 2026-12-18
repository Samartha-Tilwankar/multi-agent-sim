"""Heterogeneous market participants and Avellaneda-Stoikov market maker."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class QuotePair:
    bid: float
    ask: float
    size: int


class NaiveMarketMaker:
    """Symmetric constant half-spread baseline market maker (inventory-agnostic)."""

    def __init__(self, half_spread: float = 0.06, quote_size: int = 10) -> None:
        self.half_spread = float(half_spread)
        self.quote_size = int(quote_size)
        self.inventory: int = 0
        self.cash: float = 0.0

    def quote(self, mid: float, t_norm: float) -> QuotePair:
        return QuotePair(
            bid=round(mid - self.half_spread, 4),
            ask=round(mid + self.half_spread, 4),
            size=self.quote_size,
        )

    def on_fill(self, side: str, price: float, qty: int) -> None:
        if side == "BUY":
            self.inventory += qty
            self.cash -= price * qty
        else:
            self.inventory -= qty
            self.cash += price * qty

    def mark_to_market(self, mid: float) -> float:
        return self.cash + self.inventory * mid


class AvellanedaStoikovMM:
    """Avellaneda-Stoikov (2008) optimal market maker with inventory reservation skew.

    Reservation price : r(s, q, t) = s - q * γ * σ² * (T - t)
    Optimal spread    : δ^a + δ^b = γ * σ² * (T - t) + (2 / γ) * ln(1 + γ / κ)
    """

    def __init__(
        self,
        gamma: float = 0.12,
        sigma: float = 0.35,
        kappa: float = 2.2,
        quote_size: int = 10,
        min_half_spread: float = 0.02,
    ) -> None:
        self.gamma = float(gamma)
        self.sigma = float(sigma)
        self.kappa = float(kappa)
        self.quote_size = int(quote_size)
        self.min_half_spread = float(min_half_spread)
        self.inventory: int = 0
        self.cash: float = 0.0

    def reservation_price(self, mid: float, t_norm: float) -> float:
        tau = max(1.0 - t_norm, 0.05)
        return mid - self.inventory * self.gamma * (self.sigma ** 2) * tau

    def optimal_half_spread(self, t_norm: float) -> float:
        tau = max(1.0 - t_norm, 0.05)
        total_spread = self.gamma * (self.sigma ** 2) * tau + (2.0 / self.gamma) * math.log(
            1.0 + self.gamma / self.kappa
        )
        return max(0.5 * total_spread, self.min_half_spread)

    def quote(self, mid: float, t_norm: float) -> QuotePair:
        r_px = self.reservation_price(mid, t_norm)
        hs = self.optimal_half_spread(t_norm)
        return QuotePair(bid=round(r_px - hs, 4), ask=round(r_px + hs, 4), size=self.quote_size)

    def on_fill(self, side: str, price: float, qty: int) -> None:
        if side == "BUY":
            self.inventory += qty
            self.cash -= price * qty
        else:
            self.inventory -= qty
            self.cash += price * qty

    def mark_to_market(self, mid: float) -> float:
        return self.cash + self.inventory * mid
