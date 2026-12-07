"""
Dynamic ART-DRL — Advanced Statistical Validation Suite
=========================================================
Implements rigorous statistical tests to validate deep reinforcement learning models:
1. Stationary Block Bootstrap (Politis & Romano, 1994)
2. Monte Carlo Trade Shuffling test
3. Hansen's Superior Predictive Ability (SPA) test (Hansen, 2005)
4. Paired t-tests and Diebold-Mariano performance checks

Ensures robust defense against lookahead, selection, and multi-model mining biases.
"""

import numpy as np
import pandas as pd
from loguru import logger
from typing import Dict, Any, List, Tuple
from scipy import stats


def stationary_bootstrap(
    returns: np.ndarray,
    block_length: float = 10.0,
    n_bootstraps: int = 1000,
    risk_free_rate: float = 0.05
) -> np.ndarray:
    """
    Stationary Bootstrap of Politis and Romano (1994).
    Generates block-resampled return series preserving autocorrelation and heteroskedasticity.
    
    Parameters
    ----------
    returns : np.ndarray
        Out-of-sample daily returns.
    block_length : float
        Expected length of random blocks (geometric distribution parameter p = 1 / block_length).
    n_bootstraps : int
        Number of bootstrap replications to generate.
    risk_free_rate : float
        Annualized risk-free rate to calculate excess returns.
        
    Returns
    -------
    bootstrap_sharpes : np.ndarray
        Array of Sharpe ratios calculated on bootstrap resamples.
    """
    N = len(returns)
    bootstrap_sharpes = []
    p = 1.0 / block_length
    
    daily_rf = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
    
    for b in range(n_bootstraps):
        indices = np.zeros(N, dtype=int)
        indices[0] = np.random.randint(0, N)
        
        for i in range(1, N):
            if np.random.rand() < p:
                indices[i] = np.random.randint(0, N)
            else:
                indices[i] = (indices[i-1] + 1) % N
                
        resampled_rets = returns[indices]
        std = resampled_rets.std()
        
        if std > 0:
            excess_ret = resampled_rets - daily_rf
            sharpe = (excess_ret.mean() / std) * np.sqrt(252)
        else:
            sharpe = 0.0
            
        bootstrap_sharpes.append(sharpe)
        
    return np.array(bootstrap_sharpes)


def monte_carlo_trade_shuffling(
    prices: np.ndarray,
    signals: np.ndarray,
    initial_capital: float = 100000.0,
    leverage: float = 5.0,
    buy_cost_bps: float = 5.0,
    sell_cost_bps: float = 15.0,
    n_shuffles: int = 10000
) -> np.ndarray:
    """
    Monte Carlo Trade Shuffling test.
    Extracts active trade durations and shuffles their entry timings across the out-of-sample period,
    preserving total trades count and durations to build a randomized null performance distribution.
    """
    N = len(prices)
    buy_cost = buy_cost_bps / 10000.0
    sell_cost = sell_cost_bps / 10000.0
    
    # 1. Identify trades: (start_idx, duration)
    trades = []
    in_trade = False
    trade_start = 0
    
    for i in range(1, N):
        if signals[i-1] == 1.0 and not in_trade:
            in_trade = True
            trade_start = i
        elif signals[i-1] == 0.0 and in_trade:
            in_trade = False
            trades.append((trade_start, i - trade_start))
            
    if in_trade:
        trades.append((trade_start, N - trade_start))
        
    shuffled_returns = []
    
    # 2. Iterate shuffle steps
    for s in range(n_shuffles):
        shuffled_sig = np.zeros(N)
        
        # Valid window to place trades (avoid initial warmup & extreme end)
        valid_indices = list(range(20, N - 80))
        np.random.shuffle(valid_indices)
        
        for start, duration in trades:
            for idx in valid_indices:
                if idx + duration < N and np.sum(shuffled_sig[idx : idx + duration]) == 0:
                    shuffled_sig[idx : idx + duration] = 1.0
                    break
                    
        # Simulate backtest under shuffled signals
        cash = initial_capital
        shares = 0.0
        prev_act = 0.0
        portfolio = np.zeros(N)
        portfolio[0] = initial_capital
        
        for idx in range(1, N):
            curr_price = prices[idx]
            p_val = cash + shares * curr_price
            
            if p_val <= 0:
                portfolio[idx:] = 0.0
                break
                
            sig = shuffled_sig[idx-1]
            
            if sig != prev_act:
                target_shares = (sig * p_val * leverage) / curr_price
                diff = target_shares - shares
                cost = abs(diff) * curr_price * (buy_cost if diff > 0 else sell_cost)
                cash -= diff * curr_price + cost
                shares = target_shares
                prev_act = sig
                
            portfolio[idx] = cash + shares * curr_price
            
        final_val = portfolio[-1]
        cum_ret = (final_val / initial_capital) - 1.0
        shuffled_returns.append(cum_ret)
        
    return np.array(shuffled_returns)


def hansen_spa_test(
    benchmark_returns: np.ndarray,
    alternative_returns_matrix: np.ndarray,
    n_bootstraps: int = 1000,
    block_length: float = 10.0
) -> float:
    """
    Hansen's Superior Predictive Ability (SPA) Test (Hansen, 2005).
    Evaluates whether the benchmark model outperforms all M alternative models.
    
    Parameters
    ----------
    benchmark_returns : np.ndarray
        Daily returns of the benchmark (proposed model). Shape (N,)
    alternative_returns_matrix : np.ndarray
        Daily returns of alternative configurations. Shape (M, N)
    n_bootstraps : int
        Number of stationary bootstrap reps.
    block_length : float
        Expected block length.
        
    Returns
    -------
    p_value : float
        The SPA p-value (p < 0.05 rejects H0 that benchmark is not superior).
    """
    M, N = alternative_returns_matrix.shape
    
    # Calculate performance differentials: benchmark utility - alternative utility
    # Using excess mean return as utility check
    d = np.zeros((M, N))
    for k in range(M):
        d[k, :] = benchmark_returns - alternative_returns_matrix[k, :]
        
    d_bar = d.mean(axis=1) # Mean performance differential
    
    # Consistent estimator of variance using bootstrap sample variance
    # Generate bootstrap replicates of daily differentials
    p = 1.0 / block_length
    d_boot = np.zeros((M, n_bootstraps, N))
    
    for b in range(n_bootstraps):
        indices = np.zeros(N, dtype=int)
        indices[0] = np.random.randint(0, N)
        for i in range(1, N):
            if np.random.rand() < p:
                indices[i] = np.random.randint(0, N)
            else:
                indices[i] = (indices[i-1] + 1) % N
        for k in range(M):
            d_boot[k, b, :] = d[k, indices]
            
    # Calculate mean for each bootstrap resample
    d_bar_boot = d_boot.mean(axis=2) # Shape (M, n_bootstraps)
    
    # Calculate variance of d_bar under bootstrap resamples
    var_d_bar = d_bar_boot.var(axis=1) # Variance across bootstraps (Shape: M,)
    sigma_k = np.sqrt(var_d_bar)
    
    # Enforce variance floor to prevent division by zero
    sigma_k = np.where(sigma_k < 1e-8, 1e-8, sigma_k)
    
    # SPA Test statistic
    t_spa = np.max(np.sqrt(N) * d_bar / sigma_k)
    
    # Hansen's Null Centering (incorporating the threshold parameter)
    # Centered differentials representing the null hypothesis H0: E[d] <= 0
    d_c = np.zeros((M, N))
    for k in range(M):
        # Center differentials based on whether the mean is positive
        if d_bar[k] > -np.sqrt((var_d_bar[k] / N) * 2 * np.log(np.log(N))):
            d_c[k, :] = d[k, :] - d_bar[k]
        else:
            d_c[k, :] = d[k, :]
            
    # Recompute bootstrap statistics under centered null using ONE shared
    # stationary-bootstrap index path per replicate across all M models so
    # cross-sectional correlation between models is preserved (Hansen, 2005).
    t_spa_boot = np.zeros(n_bootstraps)
    for b in range(n_bootstraps):
        indices = np.zeros(N, dtype=int)
        indices[0] = np.random.randint(0, N)
        for i in range(1, N):
            if np.random.rand() < p:
                indices[i] = np.random.randint(0, N)
            else:
                indices[i] = (indices[i - 1] + 1) % N
        boot_means = d_c[:, indices].mean(axis=1)
        t_spa_boot[b] = np.max(np.sqrt(N) * boot_means / sigma_k)
            
        t_spa_boot[b] = np.max(np.sqrt(N) * boot_means / sigma_k)
        
    p_value = np.mean(t_spa_boot >= t_spa)
    return float(p_value)


def paired_t_test_returns(
    returns_model: np.ndarray,
    returns_baseline: np.ndarray
) -> Tuple[float, float]:
    """
    Computes a paired t-test on out-of-sample daily returns.
    """
    t_stat, p_val = stats.ttest_rel(returns_model, returns_baseline)
    return float(t_stat), float(p_val)


def _extract_trade_durations(signals: np.ndarray) -> List[int]:
    """Extract contiguous long-position durations from a binary signal array."""
    durations: List[int] = []
    in_trade = False
    start = 0
    for i in range(1, len(signals)):
        if signals[i - 1] > 0.0 and not in_trade:
            in_trade = True
            start = i
        elif signals[i - 1] <= 0.0 and in_trade:
            in_trade = False
            durations.append(i - start)
    if in_trade:
        durations.append(len(signals) - start)
    return durations


def _place_shuffled_trades(n_steps: int, durations: List[int]) -> np.ndarray:
    """Randomly place non-overlapping trade durations onto a signal array."""
    sig = np.zeros(n_steps)
    for dur in durations:
        max_start = max(21, n_steps - dur - 1)
        candidates = list(range(20, max_start))
        np.random.shuffle(candidates)
        for idx in candidates:
            if idx + dur < n_steps and np.sum(sig[idx : idx + dur]) == 0:
                sig[idx : idx + dur] = 1.0
                break
    return sig


def monte_carlo_joint_trade_shuffling(
    prices_gld: np.ndarray,
    prices_uso: np.ndarray,
    signals_gld: np.ndarray,
    signals_uso: np.ndarray,
    initial_capital: float = 100000.0,
    lev_gld: float = 5.0,
    lev_uso: float = 3.0,
    buy_cost_bps: float = 5.0,
    sell_cost_bps: float = 15.0,
    n_shuffles: int = 1000,
) -> np.ndarray:
    """Apples-to-apples Joint Monte Carlo trade shuffling for 50/50 GLD+USO portfolios."""
    n_steps = len(prices_gld)
    buy_cost = buy_cost_bps / 10000.0
    sell_cost = sell_cost_bps / 10000.0
    dur_g = _extract_trade_durations(signals_gld)
    dur_u = _extract_trade_durations(signals_uso)

    shuffled_returns = []
    for _ in range(n_shuffles):
        shuf_g = _place_shuffled_trades(n_steps, dur_g)
        shuf_u = _place_shuffled_trades(n_steps, dur_u)
        cash = initial_capital
        sh_g, sh_u = 0.0, 0.0
        prev_g, prev_u = 0.0, 0.0
        pv = initial_capital

        for idx in range(1, n_steps):
            cg, cu = prices_gld[idx], prices_uso[idx]
            pv = cash + sh_g * cg + sh_u * cu
            if pv <= 0:
                pv = 0.0
                break
            sg, su = shuf_g[idx - 1], shuf_u[idx - 1]
            if sg != prev_g:
                tgt = (sg * (pv * 0.5) * lev_gld) / cg
                diff = tgt - sh_g
                cost = abs(diff) * cg * (buy_cost if diff > 0 else sell_cost)
                cash -= diff * cg + cost
                sh_g = tgt
                prev_g = sg
            if su != prev_u:
                tgt = (su * (pv * 0.5) * lev_uso) / cu
                diff = tgt - sh_u
                cost = abs(diff) * cu * (buy_cost if diff > 0 else sell_cost)
                cash -= diff * cu + cost
                sh_u = tgt
                prev_u = su
            pv = cash + sh_g * cg + sh_u * cu

        shuffled_returns.append((pv / initial_capital) - 1.0)

    return np.array(shuffled_returns)
