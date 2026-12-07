"""
Dynamic ART-DRL — Shared Causal Walk-Forward & H-DRL Simulation Engine
========================================================================
Provides strictly leak-free Expanding/Sliding Walk-Forward calibration and
explicit cash-and-shares portfolio simulation (with realistic 5/15 bps fees)
for both pure Kalman-SMA WFA and the full Hierarchical DRL meta-policy
formulation (E_t = S_t * alpha_t * L_t).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from backtest.metrics import calculate_performance_metrics
from data.kalman_filter import create_adaptive_filter
from router.dynamic_router import DynamicRouter

GLD_1D_PATH = Path("data_cache/alpaca_GLD_1d_0e106228fcad.parquet")
USO_1D_PATH = Path("data_cache/alpaca_USO_1d_e3458f811403.parquet")

FAST_WINDOWS = [2, 3, 5, 8, 10, 15]
SLOW_WINDOWS = [20, 30, 40, 50, 60, 80, 100, 120]
STOPS = [0.05, 0.08, 0.10, 0.12, 0.15]
FEATURE_COLS = [
    "rsi_14", "macd", "macd_signal", "macd_diff", "bb_width",
    "cci_30", "dx_30", "atr_14", "return_simple", "return_log",
    "vol_rolling_30", "vol_ewma",
]


def load_aligned_gold_oil(
    gld_path: Path = GLD_1D_PATH,
    uso_path: Path = USO_1D_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load, causally Kalman-filter, preprocess, and date-align GLD & USO daily data."""
    df_gld_raw = pd.read_parquet(gld_path)
    df_uso_raw = pd.read_parquet(uso_path)
    common = df_gld_raw.index.intersection(df_uso_raw.index)
    df_gld_raw = df_gld_raw.loc[common]
    df_uso_raw = df_uso_raw.loc[common]

    df_gld_den = create_adaptive_filter(process_noise=0.3, measurement_noise=3.0).filter_ohlcv(df_gld_raw)
    df_uso_den = create_adaptive_filter(process_noise=0.8, measurement_noise=8.0).filter_ohlcv(df_uso_raw)

    from data.preprocessor import Preprocessor
    prep = Preprocessor()
    feat_gld = prep.preprocess(df_gld_den)
    feat_uso = prep.preprocess(df_uso_den)

    common_feat = feat_gld.index.intersection(feat_uso.index)
    return feat_gld.loc[common_feat], feat_uso.loc[common_feat]


def calibrate_single_asset_grid(
    prices: np.ndarray,
    smas: Dict[int, np.ndarray],
    train_start_idx: int,
    train_end_idx: int,
    asset_class: str,
    buy_cost: float = 5.0 / 10000.0,
    sell_cost: float = 15.0 / 10000.0,
) -> Tuple[int, int, float, float]:
    """Grid-search (fast, slow, leverage, stop) strictly within [train_start_idx, train_end_idx)."""
    leverages = [3.0, 5.0] if asset_class == "gold" else [1.0, 2.0, 3.0]
    n_train = train_end_idx - train_start_idx
    years_train = max(n_train / 252.0, 0.25)

    best_score = -1e9
    best_cfg: Optional[Tuple[int, int, float, float]] = None
    fallback_ret = -1e9
    fallback_cfg: Optional[Tuple[int, int, float, float]] = None

    for fast in FAST_WINDOWS:
        for slow in SLOW_WINDOWS:
            if fast >= slow or n_train <= slow + 10:
                continue

            base_signals = (smas[fast] > smas[slow]).astype(float)
            sig_shifted = np.zeros(train_end_idx)
            sig_shifted[train_start_idx + 1 :] = base_signals[train_start_idx : train_end_idx - 1]
            start_loop = train_start_idx + slow

            for lev in leverages:
                for stop in STOPS:
                    portfolio = np.zeros(train_end_idx)
                    portfolio[train_start_idx : start_loop + 1] = 100000.0
                    cash = 100000.0
                    shares = 0.0
                    prev_s = 0.0
                    trades = 0
                    in_p = False
                    peak_p = 0.0

                    for idx in range(start_loop, train_end_idx):
                        curr_p = prices[idx]
                        sig = sig_shifted[idx]
                        if in_p:
                            peak_p = max(peak_p, curr_p)
                            if (peak_p - curr_p) / peak_p > stop:
                                sig = 0.0
                        p_val = cash + shares * curr_p
                        if p_val <= 0:
                            portfolio[idx:] = 0.0
                            break
                        if sig != prev_s:
                            tgt = (p_val * sig * lev) / curr_p
                            diff = tgt - shares
                            cost = abs(diff) * curr_p * (buy_cost if diff > 0 else sell_cost)
                            cash -= diff * curr_p + cost
                            shares = tgt
                            prev_s = sig
                            trades += 1
                            if sig > 0:
                                in_p, peak_p = True, curr_p
                            else:
                                in_p, peak_p = False, 0.0
                        portfolio[idx] = cash + shares * curr_p

                    if portfolio[train_end_idx - 1] <= 0:
                        continue
                    cum_ret = portfolio[train_end_idx - 1] / portfolio[start_loop] - 1.0
                    cum_max = np.maximum.accumulate(portfolio[start_loop:train_end_idx])
                    max_dd = float(((cum_max - portfolio[start_loop:train_end_idx]) / cum_max).max())
                    trades_per_yr = trades / years_train

                    if cum_ret > fallback_ret:
                        fallback_ret = cum_ret
                        fallback_cfg = (fast, slow, lev, stop)
                    if 1.0 <= trades_per_yr <= 15.0 and max_dd < 0.55:
                        score = cum_ret / max(max_dd, 0.1)
                        if score > best_score:
                            best_score = score
                            best_cfg = (fast, slow, lev, stop)

    if best_cfg is not None:
        return best_cfg
    if fallback_cfg is not None:
        return fallback_cfg
    return (15, 80, 5.0, 0.15) if asset_class == "gold" else (10, 40, 3.0, 0.12)


def generate_wfa_schedule(
    feat_df: pd.DataFrame,
    asset_class: str,
    wfa_type: str = "sliding",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Build causal per-bar WFA gate signal S_t (shifted by 1 bar), leverage, and stop arrays."""
    prices = feat_df["close"].values
    kalman_prices = feat_df["kalman_price"].values
    dates = feat_df.index
    n = len(prices)

    smas = {w: pd.Series(kalman_prices).rolling(w).mean().values for w in FAST_WINDOWS + SLOW_WINDOWS}
    sig_out = np.zeros(n)
    lev_out = np.full(n, 5.0 if asset_class == "gold" else 3.0)
    stop_out = np.full(n, 0.15 if asset_class == "gold" else 0.12)
    logs: List[Dict[str, Any]] = []

    years_list = sorted(set(int(y) for y in dates.year if y >= 2018))
    for test_year in years_list:
        train_mask = dates.year < test_year if wfa_type == "expanding" else dates.year == (test_year - 1)
        test_mask = dates.year == test_year
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        fast_opt, slow_opt, lev_opt, stop_opt = calibrate_single_asset_grid(
            prices=prices,
            smas=smas,
            train_start_idx=int(train_idx[0]),
            train_end_idx=int(train_idx[-1]) + 1,
            asset_class=asset_class,
        )
        base_signals = (smas[fast_opt] > smas[slow_opt]).astype(float)
        for idx in test_idx:
            sig_out[idx] = base_signals[idx - 1] if idx > 0 else 0.0
            lev_out[idx] = lev_opt
            stop_out[idx] = stop_opt

        logs.append(
            {
                "year": test_year,
                "fast": fast_opt,
                "slow": slow_opt,
                "leverage": lev_opt,
                "stop": stop_opt,
            }
        )

    return sig_out, lev_out, stop_out, logs


def calibrate_live_sliding_wfa(
    df_raw: pd.DataFrame,
    process_noise: float,
    measurement_noise: float,
    asset_class: str,
    target_year: Optional[int] = None,
) -> Tuple[int, int, float, float, Dict[str, Any]]:
    """Calibrate (fast, slow, leverage, stop) strictly on prior-year bars for live Sliding WFA."""
    df_den = create_adaptive_filter(
        process_noise=process_noise,
        measurement_noise=measurement_noise,
    ).filter_ohlcv(df_raw)

    prices = df_den["close"].values
    kalman_prices = df_den["kalman_price"].values
    smas = {w: pd.Series(kalman_prices).rolling(w).mean().values for w in FAST_WINDOWS + SLOW_WINDOWS}

    idx_dt = pd.DatetimeIndex(df_den.index)
    if idx_dt.tz is None:
        idx_ny = idx_dt.tz_localize("UTC").tz_convert("America/New_York")
    else:
        idx_ny = idx_dt.tz_convert("America/New_York")

    yr = int(target_year) if target_year is not None else int(pd.Timestamp.now(tz="America/New_York").year)
    ny_years = idx_ny.year

    train_idx = np.where(ny_years == (yr - 1))[0]
    if len(train_idx) >= 180:
        t_start = int(train_idx[0])
        t_end = int(train_idx[-1]) + 1
        cal_label = f"calendar_{yr - 1}"
    else:
        prior_idx = np.where(ny_years < yr)[0]
        if len(prior_idx) >= 180:
            slice_idx = prior_idx[-252:]
            t_start = int(slice_idx[0])
            t_end = int(slice_idx[-1]) + 1
            cal_label = f"trailing_{len(slice_idx)}_pre_{yr}"
        else:
            t_end = max(len(prices) - 1, 1)
            t_start = max(0, t_end - 252)
            cal_label = "fallback_trailing_excluding_latest"

    fast_opt, slow_opt, lev_opt, stop_opt = calibrate_single_asset_grid(
        prices=prices,
        smas=smas,
        train_start_idx=t_start,
        train_end_idx=t_end,
        asset_class=asset_class,
    )
    meta = {
        "target_year": yr,
        "train_window": cal_label,
        "train_bars": int(t_end - t_start),
        "train_start": str(idx_ny[t_start].date()),
        "train_end": str(idx_ny[t_end - 1].date()),
    }
    return fast_opt, slow_opt, lev_opt, stop_opt, meta


def _predict_alpha(agent_name: str, obs: np.ndarray, agents: Dict[str, Any]) -> float:
    """Map DRL specialist output to [0.0, 1.0] via research_paper.md Eq. (14)-(15)."""
    if agent_name == "DQN":
        raw_act, _ = agents["DQN"].model.predict(obs, deterministic=True)
        return 0.25 * float(int(raw_act))
    raw_act, _ = agents[agent_name].model.predict(obs, deterministic=True)
    return float(np.clip((float(raw_act[0]) + 1.0) / 2.0, 0.0, 1.0))


def simulate_joint_wfa_portfolio(
    feat_gld: pd.DataFrame,
    feat_uso: pd.DataFrame,
    sig_gld_arr: np.ndarray,
    lev_gld_arr: np.ndarray,
    stop_gld_arr: np.ndarray,
    sig_uso_arr: np.ndarray,
    lev_uso_arr: np.ndarray,
    stop_uso_arr: np.ndarray,
    start_idx: int = 252,
    agents_gld: Optional[Dict[str, Any]] = None,
    agents_uso: Optional[Dict[str, Any]] = None,
    use_dynamic_hdrl: bool = False,
    alpha_deadband: float = 0.15,
    buy_cost: float = 5.0 / 10000.0,
    sell_cost: float = 15.0 / 10000.0,
) -> Dict[str, Any]:
    """Explicit cash-and-shares Joint GLD+USO simulator (Static WFA or Dynamic H-DRL)."""
    pg = feat_gld["close"].values
    pu = feat_uso["close"].values
    fg_mat = feat_gld[FEATURE_COLS].values
    fu_mat = feat_uso[FEATURE_COLS].values
    n = len(pg)

    log_ret_g = np.log(feat_gld["close"] / feat_gld["close"].shift(1)).fillna(0.0)
    log_ret_u = np.log(feat_uso["close"] / feat_uso["close"].shift(1)).fillna(0.0)
    vol_g_series = log_ret_g.rolling(30).std().fillna(0.0).values
    vol_u_series = log_ret_u.rolling(30).std().fillna(0.0).values

    rg = DynamicRouter()
    ru = DynamicRouter()
    if use_dynamic_hdrl:
        for k in range(max(32, start_idx - 60), start_idx):
            rg.route(pg[:k])
            ru.route(pu[:k])

    portfolio = np.zeros(n)
    portfolio[:start_idx] = 100000.0
    cash = 100000.0
    sh_g, sh_u = 0.0, 0.0
    prev_exp_g, prev_exp_u = 0.0, 0.0
    in_g, peak_g = False, 0.0
    in_u, peak_u = False, 0.0
    trades = 0
    executed_sig_g = np.zeros(n)
    executed_sig_u = np.zeros(n)

    for idx in range(start_idx, n):
        cg, cu = pg[idx], pu[idx]
        p_val = cash + sh_g * cg + sh_u * cu
        if p_val <= 0:
            portfolio[idx:] = 0.0
            break

        sg = sig_gld_arr[idx]
        su = sig_uso_arr[idx]
        w_g, w_u = 0.5, 0.5
        lev_g = lev_gld_arr[idx]
        lev_u = lev_uso_arr[idx]
        stop_g = stop_gld_arr[idx]
        stop_u = stop_uso_arr[idx]

        if use_dynamic_hdrl and agents_gld is not None and agents_uso is not None:
            ag, _, _ = rg.route(pg[:idx])
            au, _, _ = ru.route(pu[:idx])
            vg = vol_g_series[idx - 1]
            vu = vol_u_series[idx - 1]
            if vg > 0 and vu > 0:
                w_g = vu / (vg + vu)
                w_u = vg / (vg + vu)

            # Op A: volatility-adjusted leverage cap using strictly lagged volatility (idx - 1)
            lev_g = min(lev_g, max(1.0, lev_g * (0.006 / vg))) if vg > 0 else lev_g
            lev_u = min(lev_u, max(1.0, lev_u * (0.015 / vu))) if vu > 0 else lev_u

            # Op B: regime-specific stop tightening
            stop_g = min(stop_g, {"DQN": 0.05, "A2C": 0.06, "DDPG": 0.08, "PPO": 0.12}.get(ag, stop_g))
            stop_u = min(stop_u, {"DQN": 0.05, "A2C": 0.06, "DDPG": 0.08, "PPO": 0.12}.get(au, stop_u))

            pv_safe = max(p_val, 1e-8)
            obs_g = np.concatenate([fg_mat[idx - 1], [cash / pv_safe, (sh_g * cg) / pv_safe, (p_val - 100000.0) / 100000.0]]).astype(np.float32)
            obs_u = np.concatenate([fu_mat[idx - 1], [cash / pv_safe, (sh_u * cu) / pv_safe, (p_val - 100000.0) / 100000.0]]).astype(np.float32)
            alpha_g = _predict_alpha(ag, obs_g, agents_gld)
            alpha_u = _predict_alpha(au, obs_u, agents_uso)
        else:
            alpha_g, alpha_u = 1.0, 1.0

        if in_g:
            peak_g = max(peak_g, cg)
            if (peak_g - cg) / peak_g > stop_g:
                sg = 0.0
        if in_u:
            peak_u = max(peak_u, cu)
            if (peak_u - cu) / peak_u > stop_u:
                su = 0.0

        exp_g = sg * alpha_g * lev_g * w_g
        exp_u = su * alpha_u * lev_u * w_u

        # Gate rebalancing to prevent continuous micro-churn when already holding
        rebal_g = (sg == 0.0 and prev_exp_g > 0.0) or (sg > 0.0 and prev_exp_g == 0.0) or (
            use_dynamic_hdrl and sg > 0.0 and abs(exp_g - prev_exp_g) > alpha_deadband
        )
        if rebal_g and exp_g != prev_exp_g:
            tgt_g = (p_val * exp_g) / cg if sg > 0.0 else 0.0
            diff = tgt_g - sh_g
            cost = abs(diff) * cg * (buy_cost if diff > 0 else sell_cost)
            cash -= diff * cg + cost
            sh_g = tgt_g
            prev_exp_g = exp_g if tgt_g > 0 else 0.0
            trades += 1
            if tgt_g > 1e-5:
                in_g = True
                peak_g = max(peak_g, cg) if diff > 0 else peak_g
            else:
                in_g, peak_g = False, 0.0

        rebal_u = (su == 0.0 and prev_exp_u > 0.0) or (su > 0.0 and prev_exp_u == 0.0) or (
            use_dynamic_hdrl and su > 0.0 and abs(exp_u - prev_exp_u) > alpha_deadband
        )
        if rebal_u and exp_u != prev_exp_u:
            tgt_u = (p_val * exp_u) / cu if su > 0.0 else 0.0
            diff = tgt_u - sh_u
            cost = abs(diff) * cu * (buy_cost if diff > 0 else sell_cost)
            cash -= diff * cu + cost
            sh_u = tgt_u
            prev_exp_u = exp_u if tgt_u > 0 else 0.0
            trades += 1
            if tgt_u > 1e-5:
                in_u = True
                peak_u = max(peak_u, cu) if diff > 0 else peak_u
            else:
                in_u, peak_u = False, 0.0

        executed_sig_g[idx] = 1.0 if sh_g > 1e-5 else 0.0
        executed_sig_u[idx] = 1.0 if sh_u > 1e-5 else 0.0
        portfolio[idx] = cash + sh_g * cg + sh_u * cu

    rets = pd.Series(portfolio[start_idx:], index=feat_gld.index[start_idx:]).pct_change().fillna(0.0)
    metrics = calculate_performance_metrics(rets)
    metrics["total_trades"] = trades
    metrics["trades_per_year"] = trades / max((n - start_idx) / 252.0, 1.0)
    return {
        "portfolio": portfolio,
        "returns": rets.values,
        "metrics": metrics,
        "executed_sig_g": executed_sig_g,
        "executed_sig_u": executed_sig_u,
    }
