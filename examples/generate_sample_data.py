"""Generate SYNTHETIC data for a fictional minor-league team and a vendor near its park.

Nothing here is real. The "Riverside Owls" play 140 games a season (70 at
home) from April to September, 2022-2025. "Owls Corner Grill" sells more on
home-game days, and sells more still when the team is winning:

    revenue = weekday_base * (1 + TRUE_SLOPE * (pregame_wp - 0.5)) * noise

so `backstop vendor` has a known effect to recover.

    python examples/generate_sample_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "data"
SEED = 11
TEAM = "Owls"
TRUE_SLOPE = 0.9                  # +9% sales per +.100 win pct
SEASON_STRENGTH = {2022: 0.58, 2023: 0.42, 2024: 0.51, 2025: 0.36}
GAMEDAY_BASE = [3800, 3600, 3700, 4100, 5600, 6900, 5200]   # Mon..Sun
OFFDAY_BASE = 1400
SHRINK = 5.0


def main() -> None:
    rng = np.random.default_rng(SEED)
    games, sales = [], {}

    for season, p in SEASON_STRENGTH.items():
        days = pd.date_range(f"{season}-04-05", f"{season}-09-20", freq="D")
        play_days = np.sort(rng.choice(days, size=140, replace=False))
        home_flags = np.zeros(140, dtype=bool)
        home_flags[rng.choice(140, 70, replace=False)] = True
        w = 0
        for i, (d, home) in enumerate(zip(play_days, home_flags)):
            d = pd.Timestamp(d)
            pre_wp = (w + 0.5 * SHRINK) / (i + SHRINK)
            won = rng.random() < p
            games.append((season, d.date(), TEAM, int(home), "W" if won else "L"))
            if home:
                base = GAMEDAY_BASE[d.dayofweek]
                sales[d] = base * (1 + TRUE_SLOPE * (pre_wp - 0.5)) * rng.normal(1, 0.07)
            w += won
        for d in days:
            sales.setdefault(d, OFFDAY_BASE * rng.normal(1, 0.10))

    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame({"date": [d.date() for d in sales], "revenue": np.round(list(sales.values()), 2)})
    s.sort_values("date").to_csv(OUT / "sales.csv", index=False)
    pd.DataFrame(games, columns=["season", "date", "team", "home", "result"]).to_csv(
        OUT / "schedule.csv", index=False
    )
    # Illustrative Kalshi-style asks for YES on "Owls wins <= k" in a 140-game season.
    ks = list(range(55, 75))
    asks = [round(min(0.97, max(0.03, 0.5 + (k - 66.5) * 0.045)), 2) for k in ks]
    pd.DataFrame({"k": ks, "ask": asks}).to_csv(OUT / "win_total_asks.csv", index=False)
    print(f"wrote {len(s)} sales days and {len(games)} games to {OUT}")


if __name__ == "__main__":
    main()
