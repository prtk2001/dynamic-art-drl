#!/usr/bin/env python3
"""
Dynamic ART-DRL — Multi-Asset Joint Paper Trading Runner
==========================================================
Executes concurrent real-time paper trading for BOTH Gold (GLD) and Crude Oil (USO)
as a single Joint Portfolio (static 50/50 allocation split).

Applies:
- Dynamic portfolio value split (50% buying power to GLD, 50% to USO).
- Recursive Kalman Filter price denoising.
- Champion Crossover SMA signals + active trailing stops for both assets.
- Persistent state reconciliation across daily cron restarts.
- Live order execution via Alpaca Paper API.
- Integrated Joint Groq LLM risk analysis (optional if GROQ_API_KEY is set).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from alpaca.trading.enums import OrderSide
from loguru import logger

# Add root dir to path
sys.path.append(str(Path(__file__).resolve().parent))

from backtest.wfa_hdrl import calibrate_live_sliding_wfa
from config.assets import get_asset
from data.alpaca_client import AlpacaClient
from data.kalman_filter import create_adaptive_filter
from execution.alpaca_executor import AlpacaExecutor
from execution.live_state import (
    init_groq_analyst,
    load_live_state,
    reconcile_asset_state,
    save_live_state,
    upsert_bar_with_ltp,
)

SAVED_CONFIGS_PATH = Path(__file__).resolve().parent / "config" / "saved_champion_configs.json"
DEFAULT_STATE_PATH = Path(__file__).resolve().parent / "state" / "joint_paper_state.json"

_MODE_GROUP_MAP = {
    "swing_low": "low_turnover_swing_champions",
    "swing_monthly": "monthly_swing_champions",
    "swing_high": "ultra_hf_swing_champions",
}


def run_joint_live_trading(
    mode: str = "swing_monthly",
    loop_count: int = 5,
    sleep_seconds: int = 10,
    state_file: Optional[Path] = None,
    dry_run: bool = False,
) -> None:
    """Execute joint GLD + USO daily swing paper trading loop with persistent state."""
    logger.info("==================================================================")
    logger.info("    DYNAMIC ART-DRL CONCURRENT JOINT PAPER TRADING LOOP STARTED   ")
    logger.info("==================================================================")
    logger.info(
        "Portfolio Mode: {} | Max Loops: {} | Sleep: {}s | Dry-Run: {}",
        mode,
        loop_count,
        sleep_seconds,
        dry_run,
    )

    state_path = Path(state_file) if state_file else DEFAULT_STATE_PATH
    persisted_state = load_live_state(state_path)

    # 1. Initialize API clients and services
    executor = AlpacaExecutor()
    data_client = AlpacaClient()
    groq_analyst = init_groq_analyst()

    acct = executor.get_account_info()
    portfolio_value = acct["portfolio_value"] if acct["portfolio_value"] > 0.0 else 100000.0
    logger.success(
        "Connected to Alpaca Paper Sandbox! Portfolio Value: USD {:.2f} (Cash: {:.2f})",
        portfolio_value,
        acct["cash"],
    )

    # 2. Load configurations for both GLD and USO
    assets = {
        "GLD": {
            "config": get_asset("GLD"),
            "fast_w": 15,
            "slow_w": 80,
            "leverage": 5.0,
            "stop_pct": 0.15,
            "in_pos": False,
            "peak_price": 0.0,
            "prev_sig": 0.0,
            "df": pd.DataFrame(),
        },
        "USO": {
            "config": get_asset("USO"),
            "fast_w": 10,
            "slow_w": 40,
            "leverage": 3.0,
            "stop_pct": 0.12,
            "in_pos": False,
            "peak_price": 0.0,
            "prev_sig": 0.0,
            "df": pd.DataFrame(),
        },
    }

    cfg_group = _MODE_GROUP_MAP.get(mode, "monthly_swing_champions")
    if mode != "sliding_wfa":
        logger.info("Loading champion parameters from {} ({})...", SAVED_CONFIGS_PATH.name, cfg_group)
        try:
            with open(SAVED_CONFIGS_PATH, "r") as f:
                saved_data = json.load(f)

            for asset_key in ["GLD", "USO"]:
                params = saved_data[cfg_group][asset_key]
                assets[asset_key]["fast_w"] = int(params["fast_window"])
                assets[asset_key]["slow_w"] = int(params["slow_window"])
                assets[asset_key]["leverage"] = float(params["leverage_factor"])
                assets[asset_key]["stop_pct"] = float(params["stop_loss_pct"])

            logger.success("Configurations successfully parsed:")
            for k, v in assets.items():
                logger.info(
                    "  --> {}: SMA({}, {}) | Leverage={}x | Trailing Stop={}%",
                    k,
                    v["fast_w"],
                    v["slow_w"],
                    v["leverage"],
                    v["stop_pct"] * 100,
                )
        except Exception as exc:
            logger.warning("Error loading saved JSON configs: {}. Using defaults.", exc)
    else:
        logger.info("Sliding WFA Mode selected: will calibrate each asset strictly on prior-year bars after history bootstrap.")

    # 3. Bootstrap live historical data and reconcile broker state for both symbols
    bootstrap_lookback = 850 if mode == "sliding_wfa" else 550
    wfa_calibration_meta = {}
    for asset_key, item in assets.items():
        symbol = item["config"].symbol
        logger.info("Bootstrapping live historical prices up to today for {} ({})...", asset_key, symbol)
        bootstrap_df = data_client.fetch_recent_ohlcv(symbol=symbol, timeframe="1d", lookback_days=bootstrap_lookback)
        if bootstrap_df.empty:
            logger.error("Could not bootstrap live data for {}. Aborting.", asset_key)
            return

        item["df"] = bootstrap_df
        if mode == "sliding_wfa":
            asset_class = "gold" if asset_key == "GLD" else "crude_oil"
            fast_w, slow_w, lev, stop_pct, cal_meta = calibrate_live_sliding_wfa(
                df_raw=bootstrap_df,
                process_noise=item["config"].kalman_process_noise,
                measurement_noise=item["config"].kalman_measurement_noise,
                asset_class=asset_class,
            )
            item["fast_w"] = fast_w
            item["slow_w"] = slow_w
            item["leverage"] = lev
            item["stop_pct"] = stop_pct
            wfa_calibration_meta[asset_key] = {
                **cal_meta,
                "fast": fast_w,
                "slow": slow_w,
                "leverage": lev,
                "stop_pct": stop_pct,
            }
            logger.success(
                "Sliding WFA calibrated {} [{} -> {}, {} bars]: SMA({}, {}) | Leverage={}x | Trailing Stop={:.1f}%",
                asset_key,
                cal_meta["train_start"],
                cal_meta["train_end"],
                cal_meta["train_bars"],
                fast_w,
                slow_w,
                lev,
                stop_pct * 100,
            )
        pos_details = executor.get_position_details(symbol)
        reconciled = reconcile_asset_state(
            saved_entry=persisted_state.get(asset_key),
            shares_held=int(pos_details["qty"]),
            avg_entry_price=pos_details["avg_entry_price"],
            latest_price=pos_details["current_price"] or float(bootstrap_df["close"].iloc[-1]),
        )
        item.update(reconciled)
        if item["in_pos"]:
            logger.info(
                "Reconciled active {} holding: {} shares | prev_sig={} | peak_price={:.2f}",
                asset_key,
                int(pos_details["qty"]),
                item["prev_sig"],
                item["peak_price"],
            )

    # 4. Execution loop
    for loop in range(1, loop_count + 1):
        logger.info("==================== JOINT PORTFOLIO LOOP {}/{} ====================", loop, loop_count)

        acct = executor.get_account_info()
        current_portfolio_value = acct["portfolio_value"] if acct["portfolio_value"] > 0.0 else portfolio_value
        max_overnight_mult = min(float(acct.get("multiplier", 2.0)), 2.0)
        margin_safety_cap = current_portfolio_value * max_overnight_mult * 0.95
        logger.info(
            "Active Equity: USD {:.2f} | Cash: {:.2f} | Reg-T Overnight Cap: USD {:.2f}",
            current_portfolio_value,
            acct["cash"],
            margin_safety_cap,
        )

        allocated_capital_per_asset = current_portfolio_value * 0.5
        joint_status = {}
        target_signals = {}
        current_ltps = {}

        # Stage A: Evaluate signals for both assets
        for asset_key, item in assets.items():
            symbol = item["config"].symbol
            logger.info("--- Signal Evaluation for {} ({}) ---", asset_key, symbol)

            ltp, quote_ts = executor.get_latest_price_with_timestamp(symbol)
            if ltp <= 0:
                ltp = float(item["df"]["close"].iloc[-1])
                logger.warning("Live quote unavailable for {}. Using latest daily close: {:.2f}", asset_key, ltp)
            else:
                logger.info("Fetched live price for {}: {:.2f} (ts={})", asset_key, ltp, quote_ts)

            current_ltps[asset_key] = ltp
            item["df"] = upsert_bar_with_ltp(item["df"], ltp=ltp, quote_ts=quote_ts, timeframe="1d")

            kf = create_adaptive_filter(
                process_noise=item["config"].kalman_process_noise,
                measurement_noise=item["config"].kalman_measurement_noise,
            )
            df_denoised = kf.filter_ohlcv(item["df"])
            kalman_series = df_denoised["kalman_price"]
            kalman_price = float(kalman_series.iloc[-1])

            fast_sma = float(kalman_series.rolling(item["fast_w"]).mean().iloc[-1])
            slow_sma = float(kalman_series.rolling(item["slow_w"]).mean().iloc[-1])
            sig = 1.0 if fast_sma > slow_sma else 0.0
            logger.info(
                "{} Kalman={:.2f} | Fast SMA({})={:.2f} | Slow SMA({})={:.2f}",
                asset_key,
                kalman_price,
                item["fast_w"],
                fast_sma,
                item["slow_w"],
                slow_sma,
            )

            if item["in_pos"]:
                item["peak_price"] = max(item["peak_price"], ltp)
                unrealized_loss = (item["peak_price"] - ltp) / item["peak_price"]
                logger.info(
                    "{} Stop Monitor: Peak={:.2f} | Loss={:.2f}% (Limit={:.2f}%)",
                    asset_key,
                    item["peak_price"],
                    unrealized_loss * 100,
                    item["stop_pct"] * 100,
                )
                if unrealized_loss > item["stop_pct"]:
                    logger.warning("Trailing Stop triggered for {}! Liquidating.", asset_key)
                    sig = 0.0

            target_signals[asset_key] = sig
            shares_held = executor.get_position_for_symbol(symbol)
            joint_status[asset_key] = {
                "ltp": ltp,
                "kalman_price": kalman_price,
                "fast_sma": fast_sma,
                "slow_sma": slow_sma,
                "signal": sig,
                "shares_held": shares_held,
                "leverage": item["leverage"],
                "stop_pct": item["stop_pct"],
                "in_position": item["in_pos"],
            }

        # Stage B: Dynamic Margin Scaling against overnight Reg-T capacity
        required_capital = {}
        total_required_capital = 0.0
        for asset_key, sig in target_signals.items():
            req = sig * allocated_capital_per_asset * assets[asset_key]["leverage"]
            required_capital[asset_key] = req
            total_required_capital += req

        scaling_factor = 1.0
        if total_required_capital > margin_safety_cap and total_required_capital > 0:
            scaling_factor = margin_safety_cap / total_required_capital
            logger.warning(
                "Total target notional (USD {:.2f}) exceeds overnight safety cap (USD {:.2f}). Scaling by {:.4f}.",
                total_required_capital,
                margin_safety_cap,
                scaling_factor,
            )

        # Stage C: Order execution
        for asset_key, item in assets.items():
            sig = target_signals[asset_key]
            ltp = current_ltps[asset_key]
            current_shares = joint_status[asset_key]["shares_held"]

            scaled_capital = required_capital[asset_key] * scaling_factor
            target_shares = int(scaled_capital / ltp) if sig > 0.0 else 0
            trade_diff = target_shares - current_shares
            joint_status[asset_key]["target_shares"] = target_shares

            logger.info(
                "[{} EXECUTION] Signal={} | PrevSig={} | Scaled Capital=USD {:.2f} | TargetShares={} | SharesHeld={} | OrderQty={}",
                asset_key,
                sig,
                item["prev_sig"],
                scaled_capital,
                target_shares,
                current_shares,
                trade_diff,
            )

            should_trade = trade_diff != 0 and (
                sig != item["prev_sig"]
                or (sig <= 0.0 and current_shares > 0)
                or (sig > 0.0 and current_shares == 0)
            )

            if should_trade:
                if executor.has_open_orders(item["config"].symbol):
                    logger.info("Skipping {} order because an open/pending order already exists on Alpaca.", asset_key)
                else:
                    side = OrderSide.BUY if trade_diff > 0 else OrderSide.SELL
                    trade_qty = abs(trade_diff)
                    if dry_run:
                        logger.info("[DRY RUN] Would submit {} {} shares of {}.", side.value, trade_qty, asset_key)
                    else:
                        try:
                            order_id = executor.place_order(symbol=item["config"].symbol, side=side, qty=trade_qty)
                            if order_id:
                                logger.success(
                                    "Order submitted for {}! Side={} | Qty={} | Order ID={}",
                                    asset_key,
                                    side.value,
                                    trade_qty,
                                    order_id,
                                )
                                item["prev_sig"] = sig
                                if sig > 0.0:
                                    item["in_pos"] = True
                                    item["peak_price"] = max(item["peak_price"], ltp)
                                else:
                                    item["in_pos"] = False
                                    item["peak_price"] = 0.0
                        except Exception as exc:
                            logger.error("Order placement failed for {}: {}", asset_key, exc)
            else:
                if current_shares == 0 and sig <= 0.0:
                    item["prev_sig"] = 0.0
                    item["in_pos"] = False
                    item["peak_price"] = 0.0
                logger.info("No trading action required for {}.", asset_key)

        if not dry_run:
            save_live_state(
                state_path,
                {
                    "mode": mode,
                    "wfa_calibration": wfa_calibration_meta,
                    "GLD": {
                        "in_pos": assets["GLD"]["in_pos"],
                        "prev_sig": assets["GLD"]["prev_sig"],
                        "peak_price": assets["GLD"]["peak_price"],
                    },
                    "USO": {
                        "in_pos": assets["USO"]["in_pos"],
                        "prev_sig": assets["USO"]["prev_sig"],
                        "peak_price": assets["USO"]["peak_price"],
                    },
                },
            )

        # 5. Generate unified joint advisory report from Groq AI Analyst
        if groq_analyst is not None:
            try:
                logger.info("Synthesizing joint portfolio advisory report from Groq Llama 3.3...")
                market_context = {
                    "portfolio_value": current_portfolio_value,
                    "buying_power": acct["buying_power"],
                    "mode": mode,
                    "gld_status": joint_status["GLD"],
                    "uso_status": joint_status["USO"],
                }
                commentary = groq_analyst.generate_trade_commentary(1.0, market_context)
                print(f"\n[Groq AI Joint Portfolio Meta-Analyst Advisory]:\n{commentary}\n")
            except Exception as exc:
                logger.warning("Groq joint commentary generation failed: {}", exc)

        if loop < loop_count:
            logger.info("Sleeping {} seconds before next iteration...", sleep_seconds)
            time.sleep(sleep_seconds)

    logger.success("==================================================================")
    logger.success("  DYNAMIC ART-DRL CONCURRENT JOINT PAPER TRADING COMPLETED        ")
    logger.success("==================================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run concurrent multi-asset Gold + Oil paper trading on Alpaca.")
    parser.add_argument(
        "--mode",
        type=str,
        default="sliding_wfa",
        choices=["sliding_wfa", "swing_monthly", "swing_low", "swing_high"],
        help="Execution mode: 'sliding_wfa' (default Kalman+SMA WFA), 'swing_monthly', 'swing_low', or 'swing_high'.",
    )
    parser.add_argument("--loops", type=int, default=1, help="Number of execution iterations. Default is 1.")
    parser.add_argument("--sleep", type=int, default=10, help="Sleep time in seconds between loops. Default is 10.")
    parser.add_argument("--state-file", type=Path, default=None, help="Optional path for persistent state JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Compute signals without submitting orders or saving state.")
    args = parser.parse_args()

    run_joint_live_trading(
        mode=args.mode,
        loop_count=args.loops,
        sleep_seconds=args.sleep,
        state_file=args.state_file,
        dry_run=args.dry_run,
    )
