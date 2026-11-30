"""Vendor backtest: how much does a team's record move this business's sales?

Method
------
1. Keep home-game days that have sales.
2. Normalise each day's revenue by the median home-game revenue for that
   weekday, so a Saturday crowd is not mistaken for a winning streak.
3. Regress normalised revenue on the team's pregame win percentage:
       revenue / weekday_median = a + b * pregame_wp
   b is the fraction of a typical home-game day's sales gained per +1.000
   of win percentage (equivalently, b / 10 per +.100).
4. Translate to dollars per win over a season:
       loss_per_win = home_games * base_revenue * b / games
   because one extra loss lowers season win percentage by 1 / games.

This is an average sensitivity. Pregame record lags the final record, so the
estimate is conservative early in a season and slightly generous late.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backstop.data import add_pregame_record, season_records


@dataclass
class VendorSensitivity:
    team: str
    home_game_days: int
    seasons: int
    base_revenue: float          # median revenue on a home-game day
    slope: float                 # b above
    slope_se: float
    r2: float
    games_per_season: float
    home_games_per_season: float
    season_table: pd.DataFrame

    @property
    def loss_per_win(self) -> float:
        return self.home_games_per_season * self.base_revenue * self.slope / self.games_per_season

    @property
    def t_stat(self) -> float:
        return self.slope / self.slope_se if self.slope_se > 0 else float("nan")

    def season_loss(self, expected_wins: float, actual_wins: float) -> float:
        return max(0.0, (expected_wins - actual_wins) * self.loss_per_win)

    def summary(self) -> str:
        lines = [
            f"Team: {self.team}",
            f"  Home-game days analysed:      {self.home_game_days} over {self.seasons} seasons",
            f"  Typical home-game revenue:    ${self.base_revenue:,.0f}",
            f"  Sales change per +.100 W%:    {self.slope / 10:+.1%} "
            f"(t = {self.t_stat:.1f}, R^2 = {self.r2:.2f})",
            f"  Season sales per team win:    ${self.loss_per_win:,.0f}",
            "",
            "  Season    W-L      Home-game sales",
        ]
        for r in self.season_table.itertuples():
            lines.append(f"  {r.season:<8}  {r.wins}-{r.games - r.wins:<6} ${r.home_sales:,.0f}")
        return "\n".join(lines)


def run_vendor_backtest(sales: pd.DataFrame, schedule: pd.DataFrame, team: str) -> VendorSensitivity:
    sched = schedule.loc[schedule["team"] == team]
    if sched.empty:
        raise ValueError(f"no games for team {team!r}")
    sched = add_pregame_record(sched)
    home = sched.loc[sched["home"]].merge(sales, on="date", how="inner")
    if len(home) < 20:
        raise ValueError(f"only {len(home)} home-game days with sales; need at least 20")

    home["dow"] = home["date"].dt.dayofweek
    dow_med = home.groupby("dow")["revenue"].transform("median")
    y = (home["revenue"] / dow_med).to_numpy()
    x = home["pregame_wp"].to_numpy()

    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n = len(y)
    sigma2 = resid @ resid / (n - 2)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))

    rec = season_records(sched)
    sales_by_season = home.groupby("season")["revenue"].sum().rename("home_sales")
    table = rec.merge(sales_by_season, on="season", how="left").fillna({"home_sales": 0.0})

    return VendorSensitivity(
        team=team,
        home_game_days=n,
        seasons=int(rec["season"].nunique()),
        base_revenue=float(home["revenue"].median()),
        slope=float(beta[1]),
        slope_se=float(np.sqrt(cov[1, 1])),
        r2=float(r2),
        games_per_season=float(rec["games"].mean()),
        home_games_per_season=float(rec["home_games"].mean()),
        season_table=table,
    )
