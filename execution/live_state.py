"""Shared helpers for stateful daily/intraday live paper trading runners."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from loguru import logger

from agents.groq_analyst import GroqAnalyst
from router.dynamic_router import DynamicRouter

_NY_TZ = ZoneInfo("America/New_York")


def load_live_state(state_path: Path) -> Dict[str, Any]:
    """Load persisted live runner state from JSON, returning empty dict if absent."""
    if not state_path.exists():
        return {}
    try:
        with open(state_path, "r") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Could not read state file {}: {}. Starting fresh.", state_path, exc)
        return {}


def save_live_state(state_path: Path, state: Dict[str, Any]) -> None:
    """Persist live runner state atomically to JSON."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".tmp")
    payload = dict(state)
    payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(state_path)


def reconcile_asset_state(
    saved_entry: Optional[Dict[str, Any]],
    shares_held: int,
    avg_entry_price: float,
    latest_price: float,
) -> Dict[str, Any]:
    """Reconcile persisted trailing-stop and previous-signal state with live broker shares."""
    entry = saved_entry or {}
    if shares_held > 0:
        saved_prev = float(entry.get("prev_sig", 0.0))
        prev_sig = saved_prev if saved_prev > 0.0 else 1.0
        peak_price = max(
            float(entry.get("peak_price", 0.0)),
            float(avg_entry_price or 0.0),
            float(latest_price or 0.0),
        )
        return {"in_pos": True, "prev_sig": prev_sig, "peak_price": peak_price}

    return {"in_pos": False, "prev_sig": 0.0, "peak_price": 0.0}


def upsert_bar_with_ltp(
    df: pd.DataFrame,
    ltp: float,
    quote_ts: Optional[datetime] = None,
    timeframe: str = "1d",
    max_rows: int = 400,
) -> pd.DataFrame:
    """Update the latest bar in-place or append a new bar only when quote belongs to a newer session."""
    if df.empty or ltp <= 0:
        return df

    out = df.copy()
    last_ts = pd.Timestamp(out.index[-1])
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")

    ts = pd.Timestamp(quote_ts) if quote_ts is not None else pd.Timestamp.now(tz="UTC")
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")

    if timeframe == "1d":
        same_period = ts.tz_convert(_NY_TZ).date() <= last_ts.tz_convert(_NY_TZ).date()
    else:
        same_period = ts.floor("h") <= last_ts.floor("h")

    if same_period:
        last_idx = out.index[-1]
        out.at[last_idx, "close"] = float(ltp)
        out.at[last_idx, "high"] = max(float(out.at[last_idx, "high"]), float(ltp))
        out.at[last_idx, "low"] = min(float(out.at[last_idx, "low"]), float(ltp))
    else:
        prev_close = float(out["close"].iloc[-1])
        new_row = pd.DataFrame(
            {
                "open": [prev_close],
                "high": [max(prev_close, float(ltp))],
                "low": [min(prev_close, float(ltp))],
                "close": [float(ltp)],
                "volume": [float(out["volume"].iloc[-1]) if "volume" in out.columns else 0.0],
            },
            index=pd.DatetimeIndex([ts]),
        )
        out = pd.concat([out, new_row])
        if len(out) > max_rows:
            out = out.iloc[-max_rows:]

    return out


def warmup_router(router: DynamicRouter, prices: np.ndarray, tail_bars: int = 60) -> None:
    """Replay trailing price history through DynamicRouter so hysteresis reflects current regime."""
    n = len(prices)
    start = max(router.vol_lookback + 2, n - tail_bars)
    for end_idx in range(start, n):
        router.route(prices[:end_idx])


def init_groq_analyst() -> Optional[GroqAnalyst]:
    """Initialize GroqAnalyst safely; returns None if GROQ_API_KEY or SDK is unavailable."""
    try:
        return GroqAnalyst()
    except Exception as exc:
        logger.warning("GroqAnalyst disabled ({}). Continuing trading without LLM commentary.", exc)
        return None
