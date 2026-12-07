"""
Dynamic ART-DRL — Rigorous Zero-Leakage Statistical Validation Runner
======================================================================
Runs statistical validations strictly on the out-of-sample Sliding WFA Joint
Portfolio (NOT static hindsight parameters):
1. Stationary Block Bootstrap (95% Sharpe CI, Politis & Romano 1994)
2. Paired rel t-test vs Static SMA(10, 30) baseline
3. Joint Monte Carlo Trade Shuffling (1,000 runs, Joint GLD+USO trades)
4. Hansen's Superior Predictive Ability (SPA) Test across full valid (fast < slow) SMA grid
5. Authentic 20-Seed PPO Policy Variance Experiment (trained strictly on 2017 only,
   evaluated out-of-sample 2018-2026: Dynamic H-DRL vs. No-Router Standalone PPO)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from stable_baselines3 import PPO

sys.path.append(str(Path(__file__).resolve().parent))

from backtest.metrics import calculate_performance_metrics
from backtest.statistical_validation import (
    hansen_spa_test,
    monte_carlo_joint_trade_shuffling,
    paired_t_test_returns,
    stationary_bootstrap,
)
from backtest.wfa_hdrl import (
    FAST_WINDOWS,
    FEATURE_COLS,
    SLOW_WINDOWS,
    generate_wfa_schedule,
    load_aligned_gold_oil,
    simulate_joint_wfa_portfolio,
)
from config import settings
from config.assets import get_asset
from environment.reward import RewardType
from environment.trading_env import ContinuousTradingEnv


def _simulate_standalone_ppo_joint(
    feat_gld: pd.DataFrame,
    feat_uso: pd.DataFrame,
    ppo_gld: PPO,
    ppo_uso: PPO,
    start_idx: int = 252,
    buy_cost: float = 5.0 / 10000.0,
    sell_cost: float = 15.0 / 10000.0,
) -> float:
    """Evaluate a standalone seeded PPO pair directly OOS without swing gates or router."""
    pg = feat_gld["close"].values
    pu = feat_uso["close"].values
    fg = feat_gld[FEATURE_COLS].values
    fu = feat_uso[FEATURE_COLS].values

    cash = 100000.0
    sh_g, sh_u = 0.0, 0.0
    prev_g, prev_u = 0.0, 0.0
    n = len(pg)

    for idx in range(start_idx, n):
        cg, cu = pg[idx], pu[idx]
        p_val = cash + sh_g * cg + sh_u * cu
        if p_val <= 0:
            return -100.0

        pv_safe = max(p_val, 1e-8)
        obs_g = np.concatenate([fg[idx - 1], [cash / pv_safe, (sh_g * cg) / pv_safe, (p_val - 100000.0) / 100000.0]]).astype(np.float32)
        obs_u = np.concatenate([fu[idx - 1], [cash / pv_safe, (sh_u * cu) / pv_safe, (p_val - 100000.0) / 100000.0]]).astype(np.float32)

        act_g = float(ppo_gld.predict(obs_g, deterministic=True)[0][0])
        act_u = float(ppo_uso.predict(obs_u, deterministic=True)[0][0])

        if act_g != prev_g:
            tgt_g = (act_g * (p_val * 0.5) * 5.0) / cg if act_g > 0 else max(sh_g * (1.0 + act_g), 0.0)
            diff = tgt_g - sh_g
            cost = abs(diff) * cg * (buy_cost if diff > 0 else sell_cost)
            cash -= diff * cg + cost
            sh_g = tgt_g
            prev_g = act_g

        if act_u != prev_u:
            tgt_u = (act_u * (p_val * 0.5) * 3.0) / cu if act_u > 0 else max(sh_u * (1.0 + act_u), 0.0)
            diff = tgt_u - sh_u
            cost = abs(diff) * cu * (buy_cost if diff > 0 else sell_cost)
            cash -= diff * cu + cost
            sh_u = tgt_u
            prev_u = act_u

    final_val = cash + sh_g * pg[-1] + sh_u * pu[-1]
    return float((final_val / 100000.0 - 1.0) * 100.0)


def run_full_statistical_validation() -> None:
    logger.info("==================================================================")
    logger.info("   DYNAMIC ART-DRL AUTHENTIC OOS STATISTICAL VALIDATION SUITE     ")
    logger.info("==================================================================")

    np.random.seed(42)
    feat_gld, feat_uso = load_aligned_gold_oil()
    dates = feat_gld.index
    start_idx = 252  # Out-of-sample start (2018-01+)

    pg = feat_gld["close"].values
    pu = feat_uso["close"].values
    kg = feat_gld["kalman_price"].values
    ku = feat_uso["kalman_price"].values
    n = len(pg)

    # ── 1. Simulate Authentic Out-of-Sample Sliding WFA Portfolio ─────────────
    logger.info("Generating strict OOS Sliding WFA schedules and simulating cash portfolio...")
    sig_g_sli, lev_g_sli, stop_g_sli, _ = generate_wfa_schedule(feat_gld, "gold", "sliding")
    sig_u_sli, lev_u_sli, stop_u_sli, _ = generate_wfa_schedule(feat_uso, "crude_oil", "sliding")

    res_wfa = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso,
        sig_g_sli, lev_g_sli, stop_g_sli,
        sig_u_sli, lev_u_sli, stop_u_sli,
        start_idx=start_idx,
        use_dynamic_hdrl=False,
    )
    returns_wfa = res_wfa["returns"]
    wfa_cum_ret_pct = res_wfa["metrics"]["cumulative_return"] * 100.0
    logger.info(
        "Sliding WFA OOS Portfolio: Cum={:.2f}% | Sharpe={:.3f} | MDD={:.2f}%",
        wfa_cum_ret_pct,
        res_wfa["metrics"]["sharpe_ratio"],
        res_wfa["metrics"]["max_drawdown"] * 100.0,
    )

    # ── TEST 1: Stationary Block Bootstrap ────────────────────────────────────
    logger.info("Executing Stationary Block Bootstrap (B = 1000 resamples)...")
    boot_sharpes = stationary_bootstrap(returns_wfa, block_length=10.0, n_bootstraps=1000)
    mean_sharpe = float(boot_sharpes.mean())
    ci_lower = float(np.percentile(boot_sharpes, 2.5))
    ci_upper = float(np.percentile(boot_sharpes, 97.5))

    # ── TEST 2: Apples-to-Apples Joint Monte Carlo Trade Shuffling ────────────
    logger.info("Executing Joint Monte Carlo Trade Shuffling (1,000 runs)...")
    shuffled_rets = monte_carlo_joint_trade_shuffling(
        prices_gld=pg[start_idx:],
        prices_uso=pu[start_idx:],
        signals_gld=res_wfa["executed_sig_g"][start_idx:],
        signals_uso=res_wfa["executed_sig_u"][start_idx:],
        initial_capital=100000.0,
        lev_gld=5.0,
        lev_uso=3.0,
        buy_cost_bps=5.0,
        sell_cost_bps=15.0,
        n_shuffles=1000,
    )
    actual_wfa_dec = res_wfa["metrics"]["cumulative_return"]
    p_mc = float(np.mean(shuffled_rets >= actual_wfa_dec))

    # ── TEST 3: Hansen's SPA Test vs Full Valid SMA Grid (M = 45 pairs) ───────
    logger.info("Executing Hansen's SPA test across full valid (fast < slow) SMA grid...")
    buy_cost = 5.0 / 10000.0
    sell_cost = 15.0 / 10000.0
    alt_returns = []
    returns_sma_10_30 = None

    for f_win in FAST_WINDOWS:
        for s_win in SLOW_WINDOWS:
            if f_win >= s_win:
                continue
            s_g = (pd.Series(kg).rolling(f_win).mean() > pd.Series(kg).rolling(s_win).mean()).astype(float).shift(1).fillna(0.0).values
            s_u = (pd.Series(ku).rolling(f_win).mean() > pd.Series(ku).rolling(s_win).mean()).astype(float).shift(1).fillna(0.0).values
            l_g = np.full(n, 5.0)
            l_u = np.full(n, 3.0)
            st_g = np.full(n, 0.15)
            st_u = np.full(n, 0.12)
            alt_res = simulate_joint_wfa_portfolio(
                feat_gld, feat_uso, s_g, l_g, st_g, s_u, l_u, st_u,
                start_idx=start_idx, use_dynamic_hdrl=False,
                buy_cost=buy_cost, sell_cost=sell_cost,
            )
            alt_returns.append(alt_res["returns"])
            if f_win == 10 and s_win == 30:
                returns_sma_10_30 = alt_res["returns"]

    alt_returns_matrix = np.array(alt_returns)
    p_spa = hansen_spa_test(returns_wfa, alt_returns_matrix, n_bootstraps=1000, block_length=10.0)

    # ── TEST 4: Paired t-Test vs Static SMA(10, 30) ───────────────────────────
    t_stat, p_val_t = paired_t_test_returns(returns_wfa, returns_sma_10_30)

    # ── TEST 5: Authentic 20-Seed PPO Experiment (Trained strictly on 2017) ───
    logger.info("Executing Authentic 20-Seed PPO Training Variance Experiment (train <= 2017-12-31)...")
    train_mask = dates.year < 2018
    train_end = int(np.where(train_mask)[0][-1]) + 1
    fg_train = feat_gld[FEATURE_COLS].values[:train_end]
    pg_train = pg[:train_end]
    fu_train = feat_uso[FEATURE_COLS].values[:train_end]
    pu_train = pu[:train_end]

    gld_cfg = get_asset("GLD")
    uso_cfg = get_asset("USO")
    settings.REWARD_TRANSACTION_PENALTY = 1.0

    class _PPOShim:
        def __init__(self, model: PPO) -> None:
            self.model = model

    seed_hdrl_returns = []
    seed_norouter_returns = []

    for seed in range(1, 21):
        env_g = ContinuousTradingEnv(features=fg_train, prices=pg_train, asset_config=gld_cfg, initial_capital=100000.0, reward_type=RewardType.RISK_SENSITIVE)
        env_u = ContinuousTradingEnv(features=fu_train, prices=pu_train, asset_config=uso_cfg, initial_capital=100000.0, reward_type=RewardType.RISK_SENSITIVE)
        model_g = PPO("MlpPolicy", env_g, learning_rate=3e-4, n_steps=128, batch_size=64, n_epochs=5, gamma=0.99, verbose=0, seed=seed * 42)
        model_u = PPO("MlpPolicy", env_u, learning_rate=3e-4, n_steps=128, batch_size=64, n_epochs=5, gamma=0.99, verbose=0, seed=seed * 42 + 1)
        model_g.learn(total_timesteps=4096)
        model_u.learn(total_timesteps=4096)

        hdrl_ret_pct = _eval_seeded_hdrl(feat_gld, feat_uso, sig_g_sli, lev_g_sli, stop_g_sli, sig_u_sli, lev_u_sli, stop_u_sli, start_idx, model_g, model_u)
        nr_ret_pct = _simulate_standalone_ppo_joint(feat_gld, feat_uso, model_g, model_u, start_idx=start_idx)

        seed_hdrl_returns.append(hdrl_ret_pct)
        seed_norouter_returns.append(nr_ret_pct)

    mean_hdrl = float(np.mean(seed_hdrl_returns))
    std_hdrl = float(np.std(seed_hdrl_returns))
    mean_nr = float(np.mean(seed_norouter_returns))
    std_nr = float(np.std(seed_norouter_returns))

    report_data = {
        "evaluated_portfolio": "Authentic_OOS_Sliding_WFA_Cash",
        "wfa_metrics": {
            "cumulative_return_pct": wfa_cum_ret_pct,
            "annualized_return_pct": res_wfa["metrics"]["annualised_return"] * 100.0,
            "sharpe_ratio": res_wfa["metrics"]["sharpe_ratio"],
            "max_drawdown_pct": res_wfa["metrics"]["max_drawdown"] * 100.0,
            "total_trades": int(res_wfa["metrics"]["total_trades"]),
        },
        "stationary_bootstrap": {
            "mean_sharpe": mean_sharpe,
            "95_confidence_interval": [ci_lower, ci_upper],
        },
        "monte_carlo_trade_shuffling": {
            "actual_return_pct": wfa_cum_ret_pct,
            "shuffled_mean_return_pct": float(np.mean(shuffled_rets) * 100.0),
            "shuffled_std_return_pct": float(np.std(shuffled_rets) * 100.0),
            "p_value": p_mc,
        },
        "hansen_spa_test": {
            "num_alternative_models": int(len(alt_returns)),
            "p_value": p_spa,
        },
        "paired_t_test": {
            "t_statistic": t_stat,
            "p_value": p_val_t,
        },
        "multi_seed_experiments": {
            "dynamic_hdrl_20_seeds": {
                "mean_return_pct": mean_hdrl,
                "std_return_pct": std_hdrl,
                "seed_results": seed_hdrl_returns,
            },
            "no_router_20_seeds": {
                "mean_return_pct": mean_nr,
                "std_return_pct": std_nr,
                "seed_results": seed_norouter_returns,
            },
        },
    }

    report_file = Path("results/statistical_validation_report.json")
    with open(report_file, "w") as f:
        json.dump(report_data, f, indent=4)

    print("\n" + "=" * 86)
    print("               AUTHENTIC OOS STATISTICAL VALIDATION RESULTS (ZERO LEAKAGE)")
    print("=" * 86)
    print(f"Tested WFA OOS Return / Sharpe / MDD:  {wfa_cum_ret_pct:.2f}% | {res_wfa['metrics']['sharpe_ratio']:.3f} | {res_wfa['metrics']['max_drawdown']*100:.2f}%")
    print(f"Stationary Block Bootstrap Sharpe:     {mean_sharpe:.3f} (95% CI: [{ci_lower:.3f}, {ci_upper:.3f}])")
    print(f"Paired Returns t-test vs SMA(10,30):   t = {t_stat:.3f} (p = {p_val_t:.6f})")
    print(f"Joint MC Trade Shuffling (1k runs):    p = {p_mc:.4f} (Shuffled Mean: {np.mean(shuffled_rets)*100:.2f}%)")
    print(f"Hansen SPA Test ({len(alt_returns)} SMA models):       p = {p_spa:.4f}")
    print(f"20-Seed Real PPO Dynamic H-DRL (OOS):  Mean = {mean_hdrl:.2f}%, Std = {std_hdrl:.2f}%")
    print(f"20-Seed Real PPO No-Router (OOS):      Mean = {mean_nr:.2f}%, Std = {std_nr:.2f}%")
    print("=" * 86 + "\n")


def _eval_seeded_hdrl(
    feat_gld: pd.DataFrame,
    feat_uso: pd.DataFrame,
    sig_g_sli: np.ndarray,
    lev_g_sli: np.ndarray,
    stop_g_sli: np.ndarray,
    sig_u_sli: np.ndarray,
    lev_u_sli: np.ndarray,
    stop_u_sli: np.ndarray,
    start_idx: int,
    model_g: PPO,
    model_u: PPO,
) -> float:
    """Evaluate one seeded 2017-trained PPO pair modulating the WFA swing gate."""
    class _ContinuousWrapper:
        def __init__(self, m: PPO) -> None:
            self.model = m

    # Wrap so _predict_alpha treats all 4 slots cleanly via continuous mapping:
    # For DQN slot, map continuous alpha -> discrete index {0,1,2,3,4} so _predict_alpha returns 0.25*i.
    class _DiscreteFromPPO:
        def __init__(self, m: PPO) -> None:
            self._m = m
            self.model = self

        def predict(self, obs, deterministic=True):
            raw_act, st = self._m.predict(obs, deterministic=deterministic)
            alpha = float(np.clip((float(raw_act[0]) + 1.0) / 2.0, 0.0, 1.0))
            return int(round(alpha * 4.0)), st

    agents_g = {"DQN": _DiscreteFromPPO(model_g), "PPO": _ContinuousWrapper(model_g), "DDPG": _ContinuousWrapper(model_g), "A2C": _ContinuousWrapper(model_g)}
    agents_u = {"DQN": _DiscreteFromPPO(model_u), "PPO": _ContinuousWrapper(model_u), "DDPG": _ContinuousWrapper(model_u), "A2C": _ContinuousWrapper(model_u)}

    res = simulate_joint_wfa_portfolio(
        feat_gld, feat_uso,
        sig_g_sli, lev_g_sli, stop_g_sli,
        sig_u_sli, lev_u_sli, stop_u_sli,
        start_idx=start_idx,
        agents_gld=agents_g,
        agents_uso=agents_u,
        use_dynamic_hdrl=True,
    )
    return float(res["metrics"]["cumulative_return"] * 100.0)


if __name__ == "__main__":
    run_full_statistical_validation()
