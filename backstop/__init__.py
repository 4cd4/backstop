"""Backstop: parametric cover for the businesses around a sports team.

Vendors, NIL sponsors and ticket sellers lose money when a team's season goes
wrong. Backstop measures that exposure from their own sales data, pays on
objective outcomes (wins, playoff berths, games missed) and hedges the
season-level risk on Kalshi.
"""

from backstop.pricing import (
    Quote,
    binomial_wins,
    quote_availability_cover,
    quote_season_cover,
    season_payout,
)
from backstop.vendor import VendorSensitivity, run_vendor_backtest

__all__ = [
    "run_vendor_backtest",
    "VendorSensitivity",
    "quote_season_cover",
    "quote_availability_cover",
    "season_payout",
    "binomial_wins",
    "Quote",
]

__version__ = "0.2.0"
