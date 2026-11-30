# Backstop


**Try it: [4cd4.github.io](https://4cd4.github.io)**, the customer site with live calculators for win value, season cover and NIL cover.

**Parametric cover for the businesses around a sports team. Priced from their own sales data, paid when the team's season goes wrong.**

A grill across from the ballpark, a car dealer paying a quarterback's NIL deal, a minor-league club selling next year's season tickets: all of them lose money when the team loses, and none of them can do much about it. Backstop measures that exposure from the buyer's own numbers, pays on objective outcomes (wins, playoff berths, games missed), and hedges season-level risk on Kalshi.

> **Status:** early prototype (v0.2). The vendor backtest, season-cover pricer with Kalshi hedge, NIL availability pricer and CLI work end to end on the synthetic sample data in `examples/data`. No live Kalshi integration, carrier or customer data yet.

## Who it's for

| Segment | What goes wrong | Trigger | Risk transfer |
|---|---|---|---|
| **Stadium vendors, bars, merch shops** | Losing season, smaller crowds | Season wins below a strike; missed playoffs | Kalshi win-total hedge |
| **NIL sponsors** (local businesses) | Sponsored athlete misses the season | Player misses N+ games | Backstop / carrier balance sheet |
| **Season-ticket sellers** (minor league, mid-major college) | Bad year hurts renewals | Season wins below a strike | Policy from Backstop, Kalshi hedge held by Backstop |
| **Pro and Power 4 organizations** (later) | Coach buyout after a bad year; star injury | Objective proxy: wins below X; games missed | Fronting carrier + reinsurance |

## Design rules

1. **Pay on outcomes, never on decisions.** A policy that pays when a school fires its coach lets the school choose when it gets paid. Backstop pays on "fewer than 6 wins"; the school can still fire the coach, and the policy funds it. Same for players: pay on games missed, not on benching.
2. **Insiders never touch the exchange.** Kalshi blocks athletes, coaches and team personnel from trading markets tied to their sports. Organizations and their staff buy a Backstop policy; Backstop, which has no inside information or influence, holds the hedge.
3. **Prove fit before selling.** Every vendor quote starts from a backtest of the buyer's own sales against the team's record, so the owner sees what a win has actually been worth to them.

## How it works

### 1. Vendor backtest

```
backstop vendor --sales examples/data/sales.csv --schedule examples/data/schedule.csv \
                --team Owls --strike 70
```

```
Team: Owls
  Home-game days analysed:      280 over 4 seasons
  Typical home-game revenue:    $4,656
  Sales change per +.100 W%:    +8.2% (t = 15.3, R^2 = 0.46)
  Season sales per team win:    $1,907

  Season    W-L      Home-game sales
  2022      89-51     $389,280
  2023      64-76     $338,653
  2024      67-73     $332,544
  2025      55-85     $332,910

  Suggested cover: $1,550 per win below 70 (80% of measured sales per win)
```

Home-game revenue is normalised by weekday, then regressed on the team's **pregame** win percentage (shrunk toward .500 early in the season), so the estimate uses only information available before each game. The slope converts to dollars per season win:

```
sales per win = home games × typical home-game revenue × slope / games
```

The synthetic sample has a true effect of +9% per +.100; the backtest recovers +8.2%.

### 2. Season cover and its hedge

The cover pays `rate` for every win below a strike, up to a cap:

```
payout(W) = rate × min(cap, max(0, strike − W))
          = rate × Σ_{k = strike−cap}^{strike−1} 1[W ≤ k]
```

That is a strip of binaries, so it is hedged exactly by `rate` YES contracts on each "team wins ≤ k" market. A test checks the replication for every win total.

```
backstop season --team Owls --games 140 --strike 70 --rate 300 --max-wins 10 \
                --p-win 0.47 --asks examples/data/win_total_asks.csv
```

```
Season cover: Owls, $300 per win below 70, up to 10 wins
  Max payout:       $3,000
  Expected payout:  $1,356.95
  Hedge cost:       $1,277.36
  Premium:          $1,560.49
    YES   300 x Owls wins <= 60        @ 0.21 = $66.49
    ...
    YES   300 x Owls wins <= 69        @ 0.61 = $188.00
```

Premium is the larger of model expected payout and hedge cost (asks plus Kalshi taker fees), plus margin. The asks file is illustrative, not live market data.

### 3. NIL availability cover

```
backstop nil --player "Jordan Hale" --payout 5000 --games-out 8 --remaining 30 \
             --injury-rate 0.02 --mean-out 6
```

```
Availability cover: Jordan Hale, $5,000 if out 8+ of 30 games
  Max payout:       $5,000
  Expected payout:  $638.10
  Premium:          $861.44
  Note: modelled trigger probability 12.8%
```

Games missed are simulated (per-game injury hazard, geometric absence length, truncated at season end). There is no exchange market for a single player's availability, so this risk sits on Backstop's or a carrier's balance sheet and carries a capital load.

## Quick start

```bash
pip install -e ".[dev]"
python examples/generate_sample_data.py   # fictional Riverside Owls + Owls Corner Grill, 2022-2025
pytest                                    # 31 tests
```

## Data formats

| File | Columns |
|---|---|
| `sales.csv` | `date, revenue` (multiple rows per day are summed) |
| `schedule.csv` | `season, date, team, home, result` (`home` 1/0, `result` W/L) |
| `win_total_asks.csv` | `k, ask` (YES ask on "team wins ≤ k") |

## Roadmap

- **Phase 1: vendor tooling.** POS import (Square, Toast, Clover), schedule and results feeds, live Kalshi win-total and playoff order books, pilot with vendors around 2 to 3 teams.
- **Phase 2: policies.** Season-ticket and NIL availability cover sold as policies with Backstop holding the hedge; injury base rates by sport and position.
- **Phase 3: organizations.** Parametric MGA with a fronting carrier for coach-buyout proxies and star-player availability at pro and Power 4 programs.

See [`docs/concept.md`](docs/concept.md) for the market notes.

## Project layout

```
backstop/
  data.py      load sales and schedules; pregame records; season records
  vendor.py    sales-vs-record backtest, dollars per win
  pricing.py   win distribution, season cover + Kalshi strip hedge, NIL availability cover
  cli.py       backstop vendor | season | nil
examples/      synthetic sample data and generator
tests/         unit and end-to-end tests
```

## License

MIT
