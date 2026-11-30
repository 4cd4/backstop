"""Pricing parametric sports cover.

Two products:

Season cover (vendors, sponsors, ticket sellers)
    Pays `rate` dollars for every win the team finishes below a strike,
    capped at `max_wins` wins. Payoff:
        payout(W) = rate * min(max_wins, max(0, strike - W))
    This equals a strip of binaries:
        payout(W) = rate * sum_{k = strike - max_wins}^{strike - 1} 1[W <= k]
    so it is hedged exactly by `rate` YES contracts on each Kalshi
    "wins <= k" (i.e. NO on "over k.5") market in the strip.

Availability cover (NIL sponsors)
    Pays a fixed amount if a named player misses at least `n_games` of the
    remaining schedule. There is no exchange market for this, so Backstop
    holds the risk (later: a carrier or reinsurer) and prices off a model.

Design rule: pay on an objective outcome the buyer does not control. Never
pay on a firing, a benching or a roster decision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def kalshi_taker_fee(price: float, contracts: int, rate: float = 0.07) -> float:
    """Kalshi-style taker fee: rate * C * p * (1 - p), rounded up to the cent."""
    if not 0.0 < price < 1.0:
        raise ValueError("price must be between 0 and 1")
    raw = rate * contracts * price * (1.0 - price)
    return math.ceil(round(raw * 100, 6)) / 100


def binomial_wins(games: int, p_win: float) -> np.ndarray:
    """P(W = w) for w = 0..games, with independent games at p_win."""
    if not 0.0 <= p_win <= 1.0:
        raise ValueError("p_win must be in [0, 1]")
    w = np.arange(games + 1)
    log_c = np.array([math.lgamma(games + 1) - math.lgamma(k + 1) - math.lgamma(games - k + 1) for k in w])
    with np.errstate(divide="ignore"):
        logp = log_c + w * np.log(p_win) + (games - w) * np.log1p(-p_win)
    pmf = np.exp(logp)
    return pmf / pmf.sum()


def season_payout(wins: int, strike: int, rate: float, max_wins: int) -> float:
    return rate * min(max_wins, max(0, strike - wins))


@dataclass(frozen=True)
class HedgeLeg:
    market: str
    side: str
    contracts: int
    ask: float
    cost: float


@dataclass
class Quote:
    product: str
    max_payout: float
    expected_payout: float
    hedge_cost: float | None
    premium: float
    legs: list[HedgeLeg] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            self.product,
            f"  Max payout:       ${self.max_payout:,.0f}",
            f"  Expected payout:  ${self.expected_payout:,.2f}",
        ]
        if self.hedge_cost is not None:
            lines.append(f"  Hedge cost:       ${self.hedge_cost:,.2f}")
        lines.append(f"  Premium:          ${self.premium:,.2f}")
        for leg in self.legs:
            lines.append(
                f"    {leg.side} {leg.contracts:>5} x {leg.market:<22} @ {leg.ask:.2f} = ${leg.cost:,.2f}"
            )
        lines += [f"  Note: {n}" for n in self.notes]
        return "\n".join(lines)


def quote_season_cover(
    *,
    team: str,
    strike: int,
    rate: float,
    max_wins: int,
    games: int,
    p_win: float | None = None,
    under_asks: dict[int, float] | None = None,
    margin: float = 0.15,
    fee_rate: float = 0.07,
) -> Quote:
    """Quote season cover.

    p_win:       per-game win probability, for the model expected payout
    under_asks:  {k: ask for YES on "team wins <= k"} from Kalshi, for the hedge.
                 If omitted, the cover is priced off the model only.
    """
    if rate <= 0 or max_wins <= 0 or not 0 < strike <= games:
        raise ValueError("need rate > 0, max_wins > 0, 0 < strike <= games")
    lo = strike - max_wins
    ks = list(range(max(lo, 0), strike))
    contracts = math.ceil(rate)

    expected = None
    if p_win is not None:
        pmf = binomial_wins(games, p_win)
        expected = float(sum(pmf[w] * season_payout(w, strike, rate, max_wins) for w in range(games + 1)))

    legs: list[HedgeLeg] = []
    hedge = None
    if under_asks is not None:
        missing = [k for k in ks if k not in under_asks]
        if missing:
            raise ValueError(f"missing asks for wins <= {missing}")
        hedge = 0.0
        for k in ks:
            ask = under_asks[k]
            cost = contracts * ask + kalshi_taker_fee(ask, contracts, fee_rate)
            legs.append(HedgeLeg(f"{team} wins <= {k}", "YES", contracts, ask, round(cost, 2)))
            hedge += cost
        hedge = round(hedge, 2)
        if expected is None:
            # market-implied expected payout: sum of asks is an upper bound
            expected = rate * sum(under_asks[k] for k in ks)

    if expected is None:
        raise ValueError("pass p_win, under_asks, or both")
    basis = max(expected, hedge or 0.0)
    return Quote(
        product=(
            f"Season cover: {team}, ${rate:,.0f} per win below {strike}, "
            f"up to {len(ks)} wins"
        ),
        max_payout=rate * len(ks),
        expected_payout=round(expected, 2),
        hedge_cost=hedge,
        premium=round(basis * (1 + margin), 2),
        legs=legs,
    )


def simulate_games_missed(
    remaining_games: int,
    injury_rate_per_game: float,
    mean_games_out: float,
    sims: int = 50_000,
    seed: int = 0,
) -> np.ndarray:
    """Monte Carlo games missed over the rest of a season.

    Each game the player is available, an injury occurs with probability
    `injury_rate_per_game`. Injury length in games is geometric with mean
    `mean_games_out`. Absences are truncated at the end of the season.
    """
    if remaining_games <= 0:
        raise ValueError("remaining_games must be positive")
    if not 0 <= injury_rate_per_game < 1 or mean_games_out < 1:
        raise ValueError("bad injury parameters")
    rng = np.random.default_rng(seed)
    missed = np.zeros(sims, dtype=int)
    g = np.zeros(sims, dtype=int)           # next game index per sim
    active = np.ones(sims, dtype=bool)
    p_end = 1.0 / mean_games_out
    while active.any():
        idx = np.flatnonzero(active)
        hurt = rng.random(len(idx)) < injury_rate_per_game
        g[idx] += 1
        h = idx[hurt]
        if len(h):
            length = rng.geometric(p_end, len(h))
            out = np.minimum(length, remaining_games - g[h])
            missed[h] += out
            g[h] += out
        active = g < remaining_games
    return missed


def quote_availability_cover(
    *,
    player: str,
    payout: float,
    n_games: int,
    remaining_games: int,
    injury_rate_per_game: float,
    mean_games_out: float,
    load: float = 0.35,
    sims: int = 50_000,
    seed: int = 0,
) -> Quote:
    """NIL sponsor cover: pays `payout` if `player` misses >= n_games."""
    missed = simulate_games_missed(remaining_games, injury_rate_per_game, mean_games_out, sims, seed)
    p = float((missed >= n_games).mean())
    expected = p * payout
    return Quote(
        product=f"Availability cover: {player}, ${payout:,.0f} if out {n_games}+ of {remaining_games} games",
        max_payout=payout,
        expected_payout=round(expected, 2),
        hedge_cost=None,
        premium=round(expected * (1 + load), 2),
        notes=[
            f"modelled trigger probability {p:.1%}",
            "no exchange hedge; risk held by Backstop / carrier, so the load covers capital",
        ],
    )
