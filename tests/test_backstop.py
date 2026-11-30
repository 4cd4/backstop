from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backstop import binomial_wins, quote_availability_cover, quote_season_cover, run_vendor_backtest, season_payout
from backstop.cli import main
from backstop.data import add_pregame_record, load_schedule, load_sales
from backstop.pricing import kalshi_taker_fee, simulate_games_missed

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


def synthetic(slope: float, seasons=(2021, 2022, 2023, 2024, 2025), seed: int = 1):
    rng = np.random.default_rng(seed)
    games, sales = [], []
    for s, p in zip(seasons, [0.35, 0.65, 0.45, 0.55, 0.40]):
        days = pd.date_range(f"{s}-04-01", periods=120, freq="D")
        w = 0
        for i, d in enumerate(days):
            wp = (w + 2.5) / (i + 5)
            won = rng.random() < p
            home = i % 2 == 0
            games.append((s, d, "T", home, "W" if won else "L"))
            if home:
                sales.append((d, 5000 * (1 + slope * (wp - 0.5)) * rng.normal(1, 0.02)))
            w += won
    sched = pd.DataFrame(games, columns=["season", "date", "team", "home", "result"])
    return pd.DataFrame(sales, columns=["date", "revenue"]), sched


def test_vendor_backtest_recovers_slope():
    sales, sched = synthetic(slope=1.0)
    sens = run_vendor_backtest(sales, sched, "T")
    assert sens.slope == pytest.approx(1.0, abs=0.15)
    assert sens.t_stat > 10
    # 60 home games * ~$5000 * 1.0 / 120 games ~= $2,500 per win
    assert 2000 < sens.loss_per_win < 3000


def test_vendor_backtest_no_effect():
    sales, sched = synthetic(slope=0.0)
    sens = run_vendor_backtest(sales, sched, "T")
    assert abs(sens.slope) < 0.1


def test_pregame_record_uses_only_prior_games():
    sched = pd.DataFrame({
        "season": [1, 1, 1], "date": pd.date_range("2025-01-01", periods=3),
        "team": "T", "home": True, "result": ["W", "W", "L"],
    })
    out = add_pregame_record(sched, prior_games=0.0001)
    assert out["pregame_w"].tolist() == [0, 1, 2]
    assert out["pregame_g"].tolist() == [0, 1, 2]


def test_binomial_sums_to_one_and_mean():
    pmf = binomial_wins(140, 0.47)
    assert pmf.sum() == pytest.approx(1.0)
    assert (np.arange(141) * pmf).sum() == pytest.approx(140 * 0.47)


@pytest.mark.parametrize("wins", range(0, 141, 7))
def test_hedge_strip_replicates_payout(wins):
    strike, rate, cap = 70, 300, 10
    ks = range(strike - cap, strike)
    hedge_payoff = rate * sum(1 for k in ks if wins <= k)
    assert hedge_payoff == season_payout(wins, strike, rate, cap)


def test_season_quote_with_market_hedge():
    asks = {k: 0.40 for k in range(60, 70)}
    q = quote_season_cover(team="T", strike=70, rate=200, max_wins=10, games=140,
                           p_win=0.5, under_asks=asks, margin=0.1)
    assert len(q.legs) == 10
    assert q.max_payout == 2000
    assert q.hedge_cost == pytest.approx(10 * (200 * 0.40 + kalshi_taker_fee(0.40, 200)))
    assert q.premium >= q.hedge_cost


def test_season_quote_requires_inputs():
    with pytest.raises(ValueError):
        quote_season_cover(team="T", strike=70, rate=200, max_wins=10, games=140)
    with pytest.raises(ValueError):
        quote_season_cover(team="T", strike=70, rate=200, max_wins=10, games=140, under_asks={60: 0.4})


def test_games_missed_simulation():
    none = simulate_games_missed(30, 0.0, 5, sims=2000)
    assert none.max() == 0
    low = simulate_games_missed(30, 0.01, 5, sims=20000)
    high = simulate_games_missed(30, 0.05, 5, sims=20000)
    assert (high >= 5).mean() > (low >= 5).mean()
    assert high.max() <= 30


def test_availability_quote_loads_expected_loss():
    q = quote_availability_cover(player="P", payout=5000, n_games=8, remaining_games=30,
                                 injury_rate_per_game=0.03, mean_games_out=6, load=0.35, sims=20000)
    assert 0 < q.expected_payout < 5000
    assert q.premium == pytest.approx(q.expected_payout * 1.35, abs=0.02)
    assert q.hedge_cost is None


def test_fee_formula():
    assert kalshi_taker_fee(0.5, 100) == 1.75


@pytest.mark.skipif(not (DATA / "sales.csv").exists(), reason="run examples/generate_sample_data.py")
def test_sample_data_end_to_end(capsys):
    sens = run_vendor_backtest(load_sales(DATA / "sales.csv"), load_schedule(DATA / "schedule.csv"), "Owls")
    assert sens.slope == pytest.approx(0.9, abs=0.35)
    assert main(["vendor", "--sales", str(DATA / "sales.csv"), "--schedule", str(DATA / "schedule.csv"),
                 "--team", "Owls", "--strike", "70"]) == 0
    assert main(["season", "--team", "Owls", "--games", "140", "--strike", "70", "--rate", "300",
                 "--max-wins", "10", "--p-win", "0.47", "--asks", str(DATA / "win_total_asks.csv")]) == 0
    out = capsys.readouterr().out
    assert "Season sales per team win" in out and "Hedge cost" in out
