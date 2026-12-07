"""
Dynamic ART-DRL — Live Paper Trading Runner
============================================
Executes real-time paper trading by supporting four modes:
1. 'drl'          — Runs neural network inference across trained PPO/DQN/DDPG/A2C models.
2. 'swing_low'    — Runs the low-turnover swing champion crossover strategy (~1.5 trades/yr).
3. 'swing_monthly'— Runs the monthly swing champion crossover strategy (~11 trades/yr).
4. 'swing_high'   — Runs the 2-3 trades/month swing crossover strategy.

Applies recursive Kalman Filter price denoising, manages persistent trailing stop-losses,
checks positions, and executes orders via Alpaca Paper API. Also integrates Groq LLM advisory.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from alpaca.trading.enums import OrderSide
from loguru import logger

# Add root dir to path
sys.path.append(str(Path(__file__).resolve().parent))

from config.assets import get_asset
from data.alpaca_client import AlpacaClient
from data.kalman_filter import create_adaptive_filter
from data.preprocessor import Preprocessor
from execution.alpaca_executor import AlpacaExecutor
from execution.live_state import (
    init_groq_analyst,
    load_live_state,
    reconcile_asset_state,
    save_live_state,
    upsert_bar_with_ltp,
    warmup_router,
)
from router.dynamic_router import DynamicRouter

SAVED_CONFIGS_PATH = Path(__file__).resolve().parent / "config" / "saved_champion_configs.json"
DEFAULT_STATE_DIR = Path(__file__).resolve().parent / "state"
DRL_REBAL_DEADBAND = 0.15

_MODE_GROUP_MAP = {
    "swing_low": "low_turnover_swing_champions",
    "swing_monthly": "monthly_swing_champions",
    "swing_high": "ultra_hf_swing_champions",
}


def run_live_trading(
    asset_name: str = "GLD",
    timeframe: str = "1d",
    mode: str = "swing_low",
    loop_count: int = 1,
    sleep_seconds: int = 5,
    state_file: Optional[Path] = None,
    dry_run: bool = False,
) -> None:
    """Run live paper-trading execution for a single asset with persistent broker state."""
    logger.info("==================================================================")
    logger.info("       DYNAMIC ART-DRL LIVE PAPER EXECUTION LOOP STARTED          ")
    logger.info("==================================================================")
    logger.info(
        "Asset: {} | Timeframe: {} | Mode: {} | Max Loops: {} | Dry-Run: {}",
        asset_name,
        timeframe,
        mode,
        loop_count,
        dry_run,
    )

    state_path = (
        Path(state_file)
        if state_file
        else DEFAULT_STATE_DIR / f"single_{asset_name}_{timeframe}_{mode}.json"
    )
    persisted_state = load_live_state(state_path)

    # ── 1. Setup Controllers & Broker Executors ──────────────────────────────
    asset_config = get_asset(asset_name)
    router = DynamicRouter()
    groq_analyst = init_groq_analyst()

    logger.info("Initialising Alpaca US paper trading executor...")
    executor = AlpacaExecutor()
    data_client = AlpacaClient()

    acct = executor.get_account_info()
    portfolio_value = acct["portfolio_value"] if acct["portfolio_value"] > 0 else asset_config.initial_capital
    logger.success(
        "Connected to Alpaca Paper Sandbox! Portfolio Value: USD {:.2f} (Cash: {:.2f})",
        portfolio_value,
        acct["cash"],
    )

    # ── 2. Configure Trading Parameters based on Mode ───────────────────────
    leverage = 1.0
    fast_w, slow_w = 10, 50
    stop_pct = 0.05
    dqn, ppo, ddpg, a2c = None, None, None, None

    if mode == "drl":
        # Lazy-import SB3/PyTorch only when DRL inference is requested.
        from agents.a2c_agent import A2CAgent
        from agents.ddpg_agent import DDPGAgent
        from agents.dqn_agent import DQNAgent
        from agents.ppo_agent import PPOAgent

        logger.info("Loading trained PyTorch DRL checkpoints from checkpoints/ ...")
        checkpoint_dir = Path(__file__).resolve().parent / "checkpoints"

        dqn = DQNAgent(); dqn.load(checkpoint_dir / f"dqn_{asset_name}_{timeframe}")
        ppo = PPOAgent(); ppo.load(checkpoint_dir / f"ppo_{asset_name}_{timeframe}")
        ddpg = DDPGAgent(); ddpg.load(checkpoint_dir / f"ddpg_{asset_name}_{timeframe}")
        a2c = A2CAgent(); a2c.load(checkpoint_dir / f"a2c_{asset_name}_{timeframe}")

        leverage = asset_config.leverage_factor
        stop_pct = asset_config.stop_loss_pct
        logger.info("DRL Mode configured: Target leverage={}x | Trailing stop={}%", leverage, stop_pct * 100)
    else:
        logger.info("Loading Swing parameters from {}...", SAVED_CONFIGS_PATH.name)
        try:
            with open(SAVED_CONFIGS_PATH, "r") as f:
                saved_data = json.load(f)

            cfg_group = _MODE_GROUP_MAP.get(mode, "low_turnover_swing_champions")
            asset_key = "GLD" if "GLD" in asset_name else "USO"

            params = saved_data[cfg_group][asset_key]
            fast_w = int(params["fast_window"])
            slow_w = int(params["slow_window"])
            leverage = float(params["leverage_factor"])
            stop_pct = float(params["stop_loss_pct"])

            logger.success("Loaded Swing Champion Parameters:")
            logger.info("  --> Trend Crossover: SMA({}, {})", fast_w, slow_w)
            logger.info("  --> Position Sizing: {}x leverage", leverage)
            logger.info("  --> Trailing Stop:   {}%", stop_pct * 100)
        except Exception as exc:
            logger.warning("Could not parse saved configs JSON: {}. Using AssetConfig defaults.", exc)
            fast_w, slow_w = asset_config.fast_window, asset_config.slow_window
            leverage = asset_config.leverage_factor
            stop_pct = asset_config.stop_loss_pct

    # ── 3. Bootstrap Live Historical Series & Reconcile State ───────────────
    logger.info("Bootstrapping live historical prices up to today for {}...", asset_config.symbol)
    df_hist = data_client.fetch_recent_ohlcv(symbol=asset_config.symbol, timeframe=timeframe, lookback_days=550)
    if df_hist.empty:
        logger.error("Could not fetch bootstrap data from Alpaca client. Aborting loop.")
        return

    warmup_router(router, df_hist["close"].values)

    pos_details = executor.get_position_details(asset_config.symbol)
    reconciled = reconcile_asset_state(
        saved_entry=persisted_state.get(asset_name),
        shares_held=int(pos_details["qty"]),
        avg_entry_price=pos_details["avg_entry_price"],
        latest_price=pos_details["current_price"] or float(df_hist["close"].iloc[-1]),
    )
    prev_action = reconciled["prev_sig"]
    in_pos = reconciled["in_pos"]
    peak_price = reconciled["peak_price"]

    if in_pos:
        logger.info(
            "Reconciled existing {} position: {} shares | prev_action={} | peak_price={:.2f}",
            asset_config.symbol,
            int(pos_details["qty"]),
            prev_action,
            peak_price,
        )

    # ── 4. Live Quote / Execution Loop ──────────────────────────────────────
    for i in range(1, loop_count + 1):
        logger.info("-------------------- Iteration {}/{} --------------------", i, loop_count)

        ltp, quote_ts = executor.get_latest_price_with_timestamp(asset_config.symbol)
        if ltp <= 0:
            ltp = float(df_hist["close"].iloc[-1])
            logger.warning("Live quote unavailable for {}. Using latest daily close: {:.2f}", asset_config.symbol, ltp)
        else:
            logger.info("Fetched live price for {}: {:.2f} (ts={})", asset_config.symbol, ltp, quote_ts)

        df_hist = upsert_bar_with_ltp(df_hist, ltp=ltp, quote_ts=quote_ts, timeframe=timeframe)

        active_agent, regime, vol_met = router.route(df_hist["close"].values)
        logger.info(
            "Regime Router: Volatility={:.5f} | Confirmed Regime={} | Selected DRL Agent={}",
            vol_met["current_vol"],
            regime.value,
            active_agent,
        )

        kf = create_adaptive_filter(
            process_noise=asset_config.kalman_process_noise,
            measurement_noise=asset_config.kalman_measurement_noise,
        )
        df_denoised = kf.filter_ohlcv(df_hist)

        acct = executor.get_account_info()
        p_val = acct["portfolio_value"] if acct["portfolio_value"] > 0 else portfolio_value
        cash = acct["cash"]
        shares = executor.get_position_for_symbol(asset_config.symbol)

        sig = 0.0
        if mode == "drl":
            preprocessor = Preprocessor()
            feature_df = preprocessor.preprocess(df_denoised)
            feature_cols = [
                "rsi_14", "macd", "macd_signal", "macd_diff",
                "bb_width", "cci_30", "dx_30", "atr_14",
                "return_simple", "return_log", "vol_rolling_30", "vol_ewma",
            ]
            latest_features = feature_df[feature_cols].values[-1]
            pv_safe = max(p_val, 1e-8)
            portfolio_state = np.array(
                [
                    cash / pv_safe,
                    (shares * ltp) / pv_safe,
                    (p_val - asset_config.initial_capital) / asset_config.initial_capital,
                ],
                dtype=np.float32,
            )
            obs = np.concatenate([latest_features, portfolio_state])

            if active_agent == "DQN":
                raw_act, _ = dqn.model.predict(obs, deterministic=True)
                action_map = {0: -1.0, 1: -0.5, 2: 0.0, 3: 0.5, 4: 1.0}
                sig = action_map.get(int(raw_act), 0.0)
            elif active_agent == "PPO":
                raw_act, _ = ppo.model.predict(obs, deterministic=True)
                sig = float(raw_act[0])
            elif active_agent == "DDPG":
                raw_act, _ = ddpg.model.predict(obs, deterministic=True)
                sig = float(raw_act[0])
            else:
                raw_act, _ = a2c.model.predict(obs, deterministic=True)
                sig = float(raw_act[0])

            sig = float(np.clip(sig, 0.0, 1.0))
        else:
            kalman_prices = df_denoised["kalman_price"]
            fast_sma = float(kalman_prices.rolling(fast_w).mean().iloc[-1])
            slow_sma = float(kalman_prices.rolling(slow_w).mean().iloc[-1])
            sig = 1.0 if fast_sma > slow_sma else 0.0
            logger.info("Swing Crossover Denoised Trend: Fast SMA={:.2f} | Slow SMA={:.2f}", fast_sma, slow_sma)

        # Trailing Stop-Loss active containment (applies in both modes)
        if in_pos:
            peak_price = max(peak_price, ltp)
            unrealized_loss = (peak_price - ltp) / peak_price
            logger.info(
                "Position Stop Monitor: Peak={:.2f} | LTP={:.2f} | Loss={:.2f}% (Limit={:.2f}%)",
                peak_price,
                ltp,
                unrealized_loss * 100,
                stop_pct * 100,
            )
            if unrealized_loss > stop_pct:
                logger.warning("Dynamic Trailing Stop-Loss Triggered! Forcing Exit Action.")
                sig = 0.0

        logger.info("Target Execution Position Sizing: sig = {:.4f}", sig)

        # 5. Margin-capped Position Sizing
        max_overnight_mult = min(float(acct.get("multiplier", 2.0)), 2.0)
        margin_safety_cap = p_val * max_overnight_mult * 0.95
        target_notional = min(sig * p_val * leverage, margin_safety_cap) if sig > 0.0 else 0.0
        target_shares = int(target_notional / ltp) if sig > 0.0 else 0
        trade_diff = target_shares - shares

        if mode == "drl":
            meaningful_rebal = (
                (sig <= 0.0 and shares > 0)
                or (shares == 0 and target_shares > 0)
                or (abs(sig - prev_action) >= DRL_REBAL_DEADBAND)
            )
        else:
            meaningful_rebal = (
                sig != prev_action
                or (sig <= 0.0 and shares > 0)
                or (sig > 0.0 and shares == 0)
            )

        # 6. Submit Paper orders to Alpaca Sandbox
        if trade_diff != 0 and meaningful_rebal:
            if executor.has_open_orders(asset_config.symbol):
                logger.info("Skipping {} order because an open/pending order already exists on Alpaca.", asset_config.symbol)
            else:
                side = OrderSide.BUY if trade_diff > 0 else OrderSide.SELL
                trade_qty = abs(trade_diff)
                logger.info(
                    "Order Check: Side={} | Qty={} | sig={:.4f} | prev_action={:.4f} | target={} | held={}",
                    side.value,
                    trade_qty,
                    sig,
                    prev_action,
                    target_shares,
                    shares,
                )
                if dry_run:
                    logger.info("[DRY RUN] Would submit {} {} shares of {}.", side.value, trade_qty, asset_config.symbol)
                else:
                    try:
                        order_id = executor.place_order(symbol=asset_config.symbol, side=side, qty=trade_qty)
                        if order_id:
                            logger.success("Alpaca Paper Order submitted! Order ID={}", order_id)
                            prev_action = sig
                            if sig > 0.0:
                                in_pos = True
                                peak_price = max(peak_price, ltp)
                            else:
                                in_pos = False
                                peak_price = 0.0
                    except Exception as exc:
                        logger.error("Alpaca Order execution failed: {}", exc)
        else:
            if shares == 0 and sig <= 0.0:
                prev_action = 0.0
                in_pos = False
                peak_price = 0.0
            logger.info("No trading order executed. Target allocation matches existing position.")

        if not dry_run:
            save_live_state(
                state_path,
                {
                    "mode": mode,
                    "timeframe": timeframe,
                    asset_name: {
                        "in_pos": in_pos,
                        "prev_sig": prev_action,
                        "peak_price": peak_price,
                    },
                },
            )

        # 7. Invoke Groq Metadata Risk Analyst
        if groq_analyst is not None:
            market_context = {
                "symbol": asset_config.symbol,
                "ltp": ltp,
                "volatility": vol_met["current_vol"],
                "regime": regime.value,
                "selected_agent": "SWING_CROSSOVER" if mode != "drl" else active_agent,
                "target_allocation": sig,
                "leverage": leverage,
                "shares_held": shares,
                "target_shares": target_shares,
                "portfolio_value": p_val,
                "kalman_price": float(df_denoised["kalman_price"].iloc[-1]),
                "mode": mode,
            }
            try:
                logger.info("Requesting advisory report from Groq Llama 3.3 Analyst...")
                commentary = groq_analyst.generate_trade_commentary(sig, market_context)
                print(f"\n[Groq AI Meta-Analyst Advisory]:\n{commentary}\n")
            except Exception as exc:
                logger.warning("Groq metadata analyst failed: {}. Continuing.", exc)

        if i < loop_count:
            logger.info("Sleeping {} seconds before next market tick...", sleep_seconds)
            time.sleep(sleep_seconds)

    logger.success("==================================================================")
    logger.success("   DYNAMIC ART-DRL LIVE PAPER EXECUTION LOOP COMPLETED            ")
    logger.success("==================================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Paper Trading execution engine.")
    parser.add_argument("--asset", type=str, default="GLD", help="Asset config name from registry.")
    parser.add_argument("--timeframe", type=str, default="1d", choices=["1d", "1h"], help="Trading timeframe.")
    parser.add_argument(
        "--mode",
        type=str,
        default="swing_low",
        choices=["drl", "swing_low", "swing_monthly", "swing_high"],
        help="Execution mode: drl checkpoint policy, swing_low, swing_monthly, or swing_high.",
    )
    parser.add_argument("--loops", type=int, default=1, help="Number of trading loops. Default is 1.")
    parser.add_argument("--sleep", type=int, default=5, help="Seconds to sleep between ticks.")
    parser.add_argument("--state-file", type=Path, default=None, help="Optional path for persistent state JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Compute signals without submitting orders or saving state.")
    args = parser.parse_args()

    run_live_trading(
        asset_name=args.asset,
        timeframe=args.timeframe,
        mode=args.mode,
        loop_count=args.loops,
        sleep_seconds=args.sleep,
        state_file=args.state_file,
        dry_run=args.dry_run,
    )
