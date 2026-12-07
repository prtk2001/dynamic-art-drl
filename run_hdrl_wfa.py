"""
Dynamic ART-DRL — Authentic Causal Walk-Forward & H-DRL Evaluator
==================================================================
Runs strict zero-leakage Expanding/Sliding WFA (explicit cash & shares with
transaction fees) and evaluates the actual H-DRL Meta-Policy (E_t = S_t * alpha_t * L_t)
using checkpoints pre-trained strictly on 2017 data (checkpoints_oos_2017/).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Any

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


def _load_pool(ckpt_dir: Path, asset: str) -> Dict[str, Any]:
    """Load the 4 pre-trained SB3 specialists for one asset."""
    pool = {
        "DQN": DQNAgent(),
        "PPO": PPOAgent(),
        "DDPG": DDPGAgent(),
        "A2C": A2CAgent(),
    }
    pool["DQN"].load(ckpt_dir / f"dqn_{asset}_1d")
    pool["PPO"].load(ckpt_dir / f"ppo_{asset}_1d")
    pool["DDPG"].load(ckpt_dir / f"ddpg_{asset}_1d")
    pool["A2C"].load(ckpt_dir / f"a2c_{asset}_1d")
    return pool


def run_comparison(ckpt_dir: Path) -> None:
    """Compare Buy & Hold, Expanding/Sliding WFA (Static), Dynamic H-DRL WFA, and Hindsight Static."""
    feat_gld, feat_uso = load_aligned_gold_oil()
    start_idx = 252

    # 1. Generate WFA schedules
    sig_g_exp, lev_g_exp, stop_g_exp, _ = generate_wfa_schedule(feat_gld, "gold", "expanding")
    sig_u_exp, lev_u_exp, stop_u_exp, _ = generate_wfa_schedule(feat_uso, "crude_oil", "expanding")
    sig_g_sli, lev_g_sli, stop_g_sli, _ = generate_wfa_schedule(feat_gld, "gold", "sliding")
    sig_u_sli, lev_u_sli, stop_u_sli, _ = generate_wfa_schedule(feat_uso, "crude_oil", "sliding")

    res_exp_static = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso, sig_g_exp, lev_g_exp, stop_g_exp, sig_u_exp, lev_u_exp, stop_u_exp,
        start_idx=start_idx, use_dynamic_hdrl=False,
    )
    res_sli_static = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso, sig_g_sli, lev_g_sli, stop_g_sli, sig_u_sli, lev_u_sli, stop_u_sli,
        start_idx=start_idx, use_dynamic_hdrl=False,
    )

    # 2. Load strictly OOS checkpoints if available
    if not (ckpt_dir / "ppo_GLD_1d.zip").exists():
        raise FileNotFoundError(
            f"Missing checkpoints in {ckpt_dir}. Run train.py --asset GLD/USO --train-end 2017-12-31 --save-dir {ckpt_dir} first."
        )
    agents_gld = _load_pool(ckpt_dir, "GLD")
    agents_uso = _load_pool(ckpt_dir, "USO")

    res_sli_hdrl = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso, sig_g_sli, lev_g_sli, stop_g_sli, sig_u_sli, lev_u_sli, stop_u_sli,
        start_idx=start_idx, agents_gld=agents_gld, agents_uso=agents_uso, use_dynamic_hdrl=True,
    )

    # 3. Hindsight Static Champion (15/80 GLD 5x 15%, 10/40 USO 3x 12%)
    kg = feat_gld["kalman_price"]
    ku = feat_uso["kalman_price"]
    h_sig_g = (kg.rolling(15).mean() > kg.rolling(80).mean()).astype(float).shift(1).fillna(0.0).values
    h_sig_u = (ku.rolling(10).mean() > ku.rolling(40).mean()).astype(float).shift(1).fillna(0.0).values
    h_lev_g = pd.Series(5.0, index=feat_gld.index).values
    h_lev_u = pd.Series(3.0, index=feat_uso.index).values
    h_stop_g = pd.Series(0.15, index=feat_gld.index).values
    h_stop_u = pd.Series(0.12, index=feat_uso.index).values
    res_hindsight = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso, h_sig_g, h_lev_g, h_stop_g, h_sig_u, h_lev_u, h_stop_u,
        start_idx=start_idx, use_dynamic_hdrl=False,
    )

    # 4. 1x Buy & Hold (50/50)
    pg = feat_gld["close"].values[start_idx:]
    pu = feat_uso["close"].values[start_idx:]
    bh_curve = (pg / pg[0]) * 50000.0 + (pu / pu[0]) * 50000.0
    bh_met = calculate_performance_metrics(pd.Series(bh_curve).pct_change().fillna(0.0))
    bh_met["total_trades"] = 0

    rows = [
        ("1x Buy & Hold (50/50)", bh_met),
        ("JOINT Expanding WFA (Cash Static)", res_exp_static["metrics"]),
        ("JOINT Sliding WFA (Cash Static)", res_sli_static["metrics"]),
        ("JOINT Sliding WFA (Real H-DRL 2017)", res_sli_hdrl["metrics"]),
        ("Static Champion (Hindsight 15/80+10/40)", res_hindsight["metrics"]),
    ]

    print("\n" + "=" * 108)
    print("       LEAK-FREE AUTHENTIC WFA & H-DRL COMPARISON (2018 - MAY 2026, EXPLICIT CASH & 20bps FEES)")
    print("=" * 108)
    print(f"{'Configuration':40s} | {'Cum Ret':12s} | {'Ann Ret':10s} | {'Max DD':9s} | {'Sharpe':7s} | {'Trades':6s}")
    print("-" * 108)
    for name, m in rows:
        print(
            f"{name:40s} | {m['cumulative_return']*100:10.2f}% | {m['annualised_return']*100:8.2f}% | "
            f"{m['max_drawdown']*100:7.2f}% | {m['sharpe_ratio']:7.3f} | {int(m['total_trades']):6d}"
        )
    print("=" * 108 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run causal zero-leakage H-DRL WFA evaluation.")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints_oos_2017"))
    args = parser.parse_args()
    run_comparison(args.checkpoint_dir)
