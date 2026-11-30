"""Load a business's sales history and a team's schedule.

CSV formats
-----------
sales.csv     date, revenue
schedule.csv  season, date, team, home, result
              home is 1/0 (or true/false); result is W or L
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read(path: str | Path, required: set[str]) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df["date"] = df["date"].dt.normalize()
    return df


def load_sales(path: str | Path) -> pd.DataFrame:
    df = _read(path, {"date", "revenue"})
    df = df.groupby("date", as_index=False)["revenue"].sum()
    if (df["revenue"] < 0).any():
        raise ValueError("revenue must be non-negative")
    return df.sort_values("date").reset_index(drop=True)


def load_schedule(path: str | Path) -> pd.DataFrame:
    df = _read(path, {"season", "date", "team", "home", "result"})
    df["result"] = df["result"].astype(str).str.upper().str.strip()
    bad = set(df["result"]) - {"W", "L"}
    if bad:
        raise ValueError(f"unexpected results: {sorted(bad)}")
    df["home"] = df["home"].astype(str).str.lower().isin({"1", "true", "t", "yes", "home", "h"})
    return df.sort_values(["season", "date"]).reset_index(drop=True)


def add_pregame_record(schedule: pd.DataFrame, prior_games: float = 5.0) -> pd.DataFrame:
    """Add each game's record *before* it was played.

    pregame_wp is shrunk toward .500 with `prior_games` phantom games, so the
    first week of a season does not swing between 0 and 1.
    """
    out = schedule.copy()
    win = (out["result"] == "W").astype(int)
    g = out.groupby(["season", "team"], sort=False)
    out["pregame_w"] = g["result"].transform(lambda r: (r == "W").astype(int).cumsum().shift(fill_value=0))
    out["pregame_g"] = g.cumcount()
    out["pregame_wp"] = (out["pregame_w"] + 0.5 * prior_games) / (out["pregame_g"] + prior_games)
    out["win"] = win
    return out


def season_records(schedule: pd.DataFrame) -> pd.DataFrame:
    """Final wins, games and home games per season."""
    s = schedule.assign(win=(schedule["result"] == "W").astype(int))
    return (
        s.groupby(["season", "team"])
        .agg(games=("win", "size"), wins=("win", "sum"), home_games=("home", "sum"))
        .reset_index()
    )
