"""Command line entry point.

    backstop vendor  --sales sales.csv --schedule schedule.csv --team Owls
    backstop season  --team Owls --games 140 --strike 70 --rate 400 --max-wins 10 --p-win 0.5
    backstop season  ... --asks asks.csv            (csv: k,ask for YES on "wins <= k")
    backstop nil     --player "J. Doe" --payout 5000 --games-out 8 --remaining 30 \
                     --injury-rate 0.02 --mean-out 6
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from backstop.data import load_schedule, load_sales
from backstop.pricing import quote_availability_cover, quote_season_cover
from backstop.vendor import run_vendor_backtest


def cmd_vendor(ns: argparse.Namespace) -> int:
    sens = run_vendor_backtest(load_sales(ns.sales), load_schedule(ns.schedule), ns.team)
    print(sens.summary())
    if ns.strike is not None:
        rate = round(sens.loss_per_win * ns.coverage / 50) * 50
        print(f"\n  Suggested cover: ${rate:,.0f} per win below {ns.strike} "
              f"({ns.coverage:.0%} of measured sales per win)")
    return 0


def cmd_season(ns: argparse.Namespace) -> int:
    asks = None
    if ns.asks:
        df = pd.read_csv(ns.asks)
        asks = {int(k): float(a) for k, a in zip(df["k"], df["ask"])}
    q = quote_season_cover(
        team=ns.team, strike=ns.strike, rate=ns.rate, max_wins=ns.max_wins,
        games=ns.games, p_win=ns.p_win, under_asks=asks, margin=ns.margin,
    )
    print(q.summary())
    return 0


def cmd_nil(ns: argparse.Namespace) -> int:
    q = quote_availability_cover(
        player=ns.player, payout=ns.payout, n_games=ns.games_out,
        remaining_games=ns.remaining, injury_rate_per_game=ns.injury_rate,
        mean_games_out=ns.mean_out, load=ns.load,
    )
    print(q.summary())
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="backstop", description="Parametric cover for the businesses around a team.")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("vendor", help="measure how a team's record moves a business's sales")
    v.add_argument("--sales", required=True)
    v.add_argument("--schedule", required=True)
    v.add_argument("--team", required=True)
    v.add_argument("--strike", type=int, help="win strike to size a suggested cover")
    v.add_argument("--coverage", type=float, default=0.8)
    v.set_defaults(func=cmd_vendor)

    s = sub.add_parser("season", help="quote season cover and its Kalshi hedge")
    s.add_argument("--team", required=True)
    s.add_argument("--games", type=int, required=True)
    s.add_argument("--strike", type=int, required=True)
    s.add_argument("--rate", type=float, required=True, help="$ per win below strike")
    s.add_argument("--max-wins", type=int, required=True)
    s.add_argument("--p-win", type=float)
    s.add_argument("--asks", help='CSV with columns k,ask for YES on "wins <= k"')
    s.add_argument("--margin", type=float, default=0.15)
    s.set_defaults(func=cmd_season)

    n = sub.add_parser("nil", help="quote NIL sponsor availability cover")
    n.add_argument("--player", required=True)
    n.add_argument("--payout", type=float, required=True)
    n.add_argument("--games-out", type=int, required=True)
    n.add_argument("--remaining", type=int, required=True)
    n.add_argument("--injury-rate", type=float, required=True)
    n.add_argument("--mean-out", type=float, required=True)
    n.add_argument("--load", type=float, default=0.35)
    n.set_defaults(func=cmd_nil)

    ns = p.parse_args(argv)
    return ns.func(ns)


if __name__ == "__main__":
    sys.exit(main())
