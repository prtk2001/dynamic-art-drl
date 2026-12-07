"""
Dynamic ART-DRL — Proper Baseline Comparisons
===============================================
Compares standard quantitative baselines against BOTH:
- Authentic Out-of-Sample Sliding WFA (Cash & Dynamic H-DRL when 2017 checkpoints exist)
- Static Champion (Hindsight 15/80 & 10/40)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parent))

from agents.a2c_agent import A2CAgent
from agents.ddpg_agent import DDPGAgent
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent
from backtest.metrics import calculate_performance_metrics
from backtest.wfa_hdrl import (
    generate_wfa_schedule,
    load_aligned_gold_oil,
    simulate_joint_wfa_portfolio,
)


def run_baseline_comparisons() -> None:
    logger.info("=" * 80)
    logger.info("    PROPER BASELINE COMPARISONS (INCLUDING STRICT OOS WFA)")
    logger.info("=" * 80)

    feat_gld, feat_uso = load_aligned_gold_oil()
    dates = feat_gld.index
    prices_gld = feat_gld["close"].values
    prices_uso = feat_uso["close"].values
    n = len(prices_gld)
    start_idx = 252

    buy_cost = 5.0 / 10000.0
    sell_cost = 15.0 / 10000.0
    results = []

    # 1. 1x Buy-and-Hold (50/50)
    portfolio_bh = (prices_gld[start_idx:] / prices_gld[start_idx]) * 50000.0 + (
        prices_uso[start_idx:] / prices_uso[start_idx]
    ) * 50000.0
    met_bh = calculate_performance_metrics(pd.Series(portfolio_bh).pct_change().fillna(0.0))
    results.append(("1x Buy-and-Hold (50/50)", met_bh, 0))

    # 2. 12-Month Momentum (5x/3x)
    mom_g = (pd.Series(prices_gld) > pd.Series(prices_gld).rolling(252).mean()).astype(float).shift(1).fillna(0.0).values
    mom_u = (pd.Series(prices_uso) > pd.Series(prices_uso).rolling(252).mean()).astype(float).shift(1).fillna(0.0).values
    res_mom = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso,
        mom_g, np.full(n, 5.0), np.full(n, 1.0),
        mom_u, np.full(n, 3.0), np.full(n, 1.0),
        start_idx=start_idx, buy_cost=buy_cost, sell_cost=sell_cost,
    )
    results.append(("12-Month Momentum (5x/3x)", res_mom["metrics"], int(res_mom["metrics"]["total_trades"])))

    # 3. Monthly Rebalanced 50/50 (5x/3x)
    portfolio_mr = np.zeros(n)
    portfolio_mr[:start_idx] = 100000.0
    cash = 100000.0
    sh_g, sh_u = 0.0, 0.0
    trades_mr = 0
    prev_month = -1
    for idx in range(start_idx, n):
        cg, cu = prices_gld[idx], prices_uso[idx]
        pv = cash + sh_g * cg + sh_u * cu
        if pv <= 0:
            portfolio_mr[idx:] = 0.0
            break
        curr_month = pd.Timestamp(dates[idx]).month
        if curr_month != prev_month:
            tgt_g = (pv * 0.5 * 5.0) / cg
            tgt_u = (pv * 0.5 * 3.0) / cu
            dg, du = tgt_g - sh_g, tgt_u - sh_u
            cg_cost = abs(dg) * cg * (buy_cost if dg > 0 else sell_cost)
            cu_cost = abs(du) * cu * (buy_cost if du > 0 else sell_cost)
            cash -= dg * cg + cg_cost + du * cu + cu_cost
            sh_g, sh_u = tgt_g, tgt_u
            trades_mr += 2
            prev_month = curr_month
        portfolio_mr[idx] = cash + sh_g * cg + sh_u * cu
    met_mr = calculate_performance_metrics(pd.Series(portfolio_mr[start_idx:]).pct_change().fillna(0.0))
    results.append(("Monthly Rebalanced (5x/3x)", met_mr, trades_mr))

    # 4. Simple SMA(10, 50) (no Kalman, no stops)
    raw_g = (pd.Series(prices_gld).rolling(10).mean() > pd.Series(prices_gld).rolling(50).mean()).astype(float).shift(1).fillna(0.0).values
    raw_u = (pd.Series(prices_uso).rolling(10).mean() > pd.Series(prices_uso).rolling(50).mean()).astype(float).shift(1).fillna(0.0).values
    res_raw = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso,
        raw_g, np.full(n, 5.0), np.full(n, 1.0),
        raw_u, np.full(n, 3.0), np.full(n, 1.0),
        start_idx=start_idx, buy_cost=buy_cost, sell_cost=sell_cost,
    )
    results.append(("Simple SMA(10,50) (no Kalman)", res_raw["metrics"], int(res_raw["metrics"]["total_trades"])))

    # 5. Authentic Out-of-Sample Sliding WFA (Static Grid)
    sig_g_sli, lev_g_sli, stop_g_sli, _ = generate_wfa_schedule(feat_gld, "gold", "sliding")
    sig_u_sli, lev_u_sli, stop_u_sli, _ = generate_wfa_schedule(feat_uso, "crude_oil", "sliding")
    res_wfa = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso,
        sig_g_sli, lev_g_sli, stop_g_sli,
        sig_u_sli, lev_u_sli, stop_u_sli,
        start_idx=start_idx, use_dynamic_hdrl=False,
    )
    results.append(("Sliding WFA (OOS Cash Static)", res_wfa["metrics"], int(res_wfa["metrics"]["total_trades"])))

    # 6. Authentic Out-of-Sample Dynamic H-DRL (if 2017 OOS checkpoints exist)
    ckpt_2017 = Path("checkpoints_oos_2017")
    if (ckpt_2017 / "ppo_GLD_1d.zip").exists():
        ag = {"DQN": DQNAgent(), "PPO": PPOAgent(), "DDPG": DDPGAgent(), "A2C": A2CAgent()}
        au = {"DQN": DQNAgent(), "PPO": PPOAgent(), "DDPG": DDPGAgent(), "A2C": A2CAgent()}
        for k, p in [("DQN", "dqn"), ("PPO", "ppo"), ("DDPG", "ddpg"), ("A2C", "a2c")]:
            ag[k].load(ckpt_2017 / f"{p}_GLD_1d")
            au[k].load(ckpt_2017 / f"{p}_USO_1d")
        res_hdrl = simulate_joint_wfa_portfolio(
            feat_gld, feat_uso,
            sig_g_sli, lev_g_sli, stop_g_sli,
            sig_u_sli, lev_u_sli, stop_u_sli,
            start_idx=start_idx, agents_gld=ag, agents_uso=au, use_dynamic_hdrl=True,
        )
        results.append(("Dynamic H-DRL Sliding WFA (OOS)", res_hdrl["metrics"], int(res_hdrl["metrics"]["total_trades"])))

    # 7. Static Hindsight Champion (15/80 GLD, 10/40 USO)
    kg = feat_gld["kalman_price"]
    ku = feat_uso["kalman_price"]
    h_g = (kg.rolling(15).mean() > kg.rolling(80).mean()).astype(float).shift(1).fillna(0.0).values
    h_u = (ku.rolling(10).mean() > ku.rolling(40).mean()).astype(float).shift(1).fillna(0.0).values
    res_hind = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso,
        h_g, np.full(n, 5.0), np.full(n, 0.15),
        h_u, np.full(n, 3.0), np.full(n, 0.12),
        start_idx=start_idx, buy_cost=buy_cost, sell_cost=sell_cost,
    )
    results.append(("Static Champion (Hindsight)", res_hind["metrics"], int(res_hind["metrics"]["total_trades"])))

    report = [
        {
            "strategy": name,
            "cumulative_return_pct": m["cumulative_return"] * 100,
            "annualized_return_pct": m["annualised_return"] * 100,
            "sharpe_ratio": m["sharpe_ratio"],
            "max_drawdown_pct": m["max_drawdown"] * 100,
            "total_trades": t,
        }
        for name, m, t in results
    ]

    with open(Path("results/baseline_comparison_report.json"), "w") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 115)
    print("            PROPER BASELINE COMPARISON — ALL STRATEGIES (2018–2026)")
    print("=" * 115)
    print(f"{'Strategy':35s} | {'Cum. Return':14s} | {'Ann. Return':12s} | {'Sharpe':8s} | {'Max. DD':10s} | {'Trades':6s}")
    print("-" * 115)
    for name, m, t in results:
        t_str = str(t) if t > 0 else "N/A"
        print(
            f"{name:35s} | {m['cumulative_return']*100:12.2f}% | "
            f"{m['annualised_return']*100:10.2f}% | {m['sharpe_ratio']:8.3f} | "
            f"{m['max_drawdown']*100:8.2f}% | {t_str:6s}"
        )
    print("=" * 115 + "\n")


if __name__ == "__main__":
    run_baseline_comparisons()
