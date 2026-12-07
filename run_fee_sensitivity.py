"""
Dynamic ART-DRL — Transaction Cost Sensitivity Sweep
=====================================================
Evaluates both:
1. Authentic OOS Sliding WFA Joint Portfolio (2018-2026)
2. Static Hindsight Champion (GLD 15/80 5x, USO 10/40 3x)
at 4 roundtrip fee levels: 10, 20, 30, and 50 bps (25%/75% buy/sell split).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

sys.path.append(str(Path(__file__).resolve().parent))

from backtest.wfa_hdrl import (
    generate_wfa_schedule,
    load_aligned_gold_oil,
    simulate_joint_wfa_portfolio,
)


def run_fee_sensitivity() -> None:
    logger.info("=" * 80)
    logger.info("    TRANSACTION COST SENSITIVITY SWEEP (10 / 20 / 30 / 50 bps)")
    logger.info("=" * 80)

    feat_gld, feat_uso = load_aligned_gold_oil()
    start_idx = 252
    n = len(feat_gld)

    # 1. Authentic OOS Sliding WFA schedules
    sig_g_wfa, lev_g_wfa, stop_g_wfa, _ = generate_wfa_schedule(feat_gld, "gold", "sliding")
    sig_u_wfa, lev_u_wfa, stop_u_wfa, _ = generate_wfa_schedule(feat_uso, "crude_oil", "sliding")

    # 2. Static Hindsight Champion signals
    kg = feat_gld["kalman_price"]
    ku = feat_uso["kalman_price"]
    sig_g_stat = (kg.rolling(15).mean() > kg.rolling(80).mean()).astype(float).shift(1).fillna(0.0).values
    sig_u_stat = (ku.rolling(10).mean() > ku.rolling(40).mean()).astype(float).shift(1).fillna(0.0).values
    lev_g_stat = np.full(n, 5.0)
    lev_u_stat = np.full(n, 3.0)
    stop_g_stat = np.full(n, 0.15)
    stop_u_stat = np.full(n, 0.12)

    fee_configs = [
        {"label": "10 bps", "buy_bps": 2.5, "sell_bps": 7.5},
        {"label": "20 bps", "buy_bps": 5.0, "sell_bps": 15.0},
        {"label": "30 bps", "buy_bps": 7.5, "sell_bps": 22.5},
        {"label": "50 bps", "buy_bps": 12.5, "sell_bps": 37.5},
    ]

    wfa_results = []
    static_results = []

    for fc in fee_configs:
        buy_cost = fc["buy_bps"] / 10000.0
        sell_cost = fc["sell_bps"] / 10000.0

        res_wfa = simulate_joint_wfa_portfolio(
            feat_gld, feat_uso,
            sig_g_wfa, lev_g_wfa, stop_g_wfa,
            sig_u_wfa, lev_u_wfa, stop_u_wfa,
            start_idx=start_idx, buy_cost=buy_cost, sell_cost=sell_cost,
        )
        m_w = res_wfa["metrics"]
        wfa_results.append({
            "suite": "Sliding_WFA_OOS",
            "fee_label": fc["label"],
            "buy_bps": fc["buy_bps"],
            "sell_bps": fc["sell_bps"],
            "cumulative_return_pct": m_w["cumulative_return"] * 100,
            "annualized_return_pct": m_w["annualised_return"] * 100,
            "sharpe_ratio": m_w["sharpe_ratio"],
            "max_drawdown_pct": m_w["max_drawdown"] * 100,
            "total_trades": int(m_w["total_trades"]),
        })

        res_st = simulate_joint_wfa_portfolio(
            feat_gld, feat_uso,
            sig_g_stat, lev_g_stat, stop_g_stat,
            sig_u_stat, lev_u_stat, stop_u_stat,
            start_idx=start_idx, buy_cost=buy_cost, sell_cost=sell_cost,
        )
        m_s = res_st["metrics"]
        static_results.append({
            "suite": "Static_Champion_Hindsight",
            "fee_label": fc["label"],
            "buy_bps": fc["buy_bps"],
            "sell_bps": fc["sell_bps"],
            "cumulative_return_pct": m_s["cumulative_return"] * 100,
            "annualized_return_pct": m_s["annualised_return"] * 100,
            "sharpe_ratio": m_s["sharpe_ratio"],
            "max_drawdown_pct": m_s["max_drawdown"] * 100,
            "total_trades": int(m_s["total_trades"]),
        })

    report_path = Path("results/fee_sensitivity_report.json")
    with open(report_path, "w") as f:
        json.dump({"sliding_wfa_oos": wfa_results, "static_champion_hindsight": static_results}, f, indent=4)

    for title, rows in [("SLIDING WFA (STRICT OOS)", wfa_results), ("STATIC CHAMPION (HINDSIGHT)", static_results)]:
        print("\n" + "=" * 100)
        print(f"            TRANSACTION COST SENSITIVITY — {title}")
        print("=" * 100)
        print(f"{'Fee (bps)':12s} | {'Cum. Return':14s} | {'Ann. Return':12s} | {'Sharpe':8s} | {'Max. DD':10s} | {'Trades':6s}")
        print("-" * 100)
        for r in rows:
            print(
                f"{r['fee_label']:12s} | {r['cumulative_return_pct']:12.2f}% | "
                f"{r['annualized_return_pct']:10.2f}% | {r['sharpe_ratio']:8.3f} | "
                f"{r['max_drawdown_pct']:8.2f}% | {r['total_trades']:6d}"
            )
    print("=" * 100 + "\n")


if __name__ == "__main__":
    run_fee_sensitivity()
