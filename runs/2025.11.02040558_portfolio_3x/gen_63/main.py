"""
Multi-Asset Portfolio Trading Strategy - Always In Position

Portfolio: BTC 40% | ETH 40% | SOL 20%
Leverage: 3x max per asset
Position: Always in market (-3x to +3x)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import vectorbt as vbt
from typing import Dict


# EVOLVE-BLOCK-START

# Portfolio allocation
CAPITAL_ALLOCATION = {
    'BTC': 0.40,
    'ETH': 0.40,
    'SOL': 0.20
}

MAX_LEVERAGE = 3.0


def calculate_simple_signals(df: pd.DataFrame) -> pd.Series:
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    # Import VectorBT for indicators
    import vectorbt as vbt
    
    # Calculate asset volatility classification
    daily_returns = close.pct_change()
    rolling_volatility = daily_returns.rolling(20).std()
    btc_vol_threshold = 0.012  # BTC typically has lower volatility
    eth_vol_threshold = 0.025  # ETH medium volatility
    sol_vol_threshold = 0.035  # SOL typically has higher volatility
    
    is_btc = rolling_volatility < btc_vol_threshold
    is_eth = (rolling_volatility >= btc_vol_threshold) & (rolling_volatility <= sol_vol_threshold)
    is_sol = rolling_volatility > sol_vol_threshold
    
    # Asset-specific parameters
    # Hysteresis: BTC (tighter), ETH (standard), SOL (wider)
    hysteresis_multiplier = pd.Series(1.0, index=df.index)
    hysteresis_multiplier[is_btc] = 0.8
    hysteresis_multiplier[is_sol] = 1.2
    
    # Volume confirmation: BTC (stricter), SOL (more sensitive)
    volume_factor = pd.Series(1.5, index=df.index)
    volume_factor[is_btc] = 1.7
    volume_factor[is_sol] = 1.3
    
    # Core indicators
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()
    rsi = vbt.RSI.run(close, window=14).rsi
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # Calculate trend strength with adaptive hysteresis
    ema_diff = (ema_fast - ema_slow) / close
    base_hysteresis = 0.003
    adaptive_hysteresis = base_hysteresis * hysteresis_multiplier * vol_factor
    
    # Define multi-level trend zones
    very_bullish = ema_diff > 2 * adaptive_hysteresis
    moderately_bullish = (ema_diff > adaptive_hysteresis) & (ema_diff <= 2 * adaptive_hysteresis)
    neutral_zone = (ema_diff >= -adaptive_hysteresis) & (ema_diff <= adaptive_hysteresis)
    moderately_bearish = (ema_diff < -adaptive_hysteresis) & (ema_diff >= -2 * adaptive_hysteresis)
    very_bearish = ema_diff < -2 * adaptive_hysteresis
    
    # Volume confirmation with asset-specific thresholds
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * volume_factor
    
    # Create signal scoring system (0-5 points)
    signal_score = pd.Series(0, index=df.index)
    
    # Trend direction points (max 2)
    signal_score[moderately_bullish] += 1
    signal_score[very_bullish] += 2
    signal_score[moderately_bearish] += 1
    signal_score[very_bearish] += 2
    
    # Momentum confirmation points (max 2)
    signal_score[(rsi > 50) & (macd_hist > 0)] += 1
    signal_score[(rsi > 60) & (macd_hist > macd_hist.rolling(20).mean())] += 1
    signal_score[(rsi < 50) & (macd_hist < 0)] += 1
    signal_score[(rsi < 40) & (macd_hist < macd_hist.rolling(20).mean())] += 1
    
    # Volume confirmation points (max 1)
    signal_score[vol_surge & (obv > obv_ma)] += 1
    
    # Map score to position strength
    position = pd.Series(0.0, index=df.index)
    
    # Bullish positions
    position[signal_score >= 4] = MAX_LEVERAGE  # Strong conviction (3x)
    position[signal_score == 3] = MAX_LEVERAGE * 0.67  # Moderate conviction (2x)
    position[signal_score == 2] = MAX_LEVERAGE * 0.33  # Weak conviction (1x)
    
    # Bearish positions
    position[signal_score <= -4] = -MAX_LEVERAGE  # Strong conviction (-3x)
    position[signal_score == -3] = -MAX_LEVERAGE * 0.67  # Moderate conviction (-2x)
    position[signal_score == -2] = -MAX_LEVERAGE * 0.33  # Weak conviction (-1x)
    
    # Funding rate contrarian signals with momentum confirmation
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        extreme_long = funding > (funding_ma + 1.5 * funding_std)
        extreme_short = funding < (funding_ma - 1.5 * funding_std)
        
        # Contrarian short with momentum confirmation
        contrarian_short = extreme_long & (rsi > 60) & (macd_hist < 0)
        position[contrarian_short & (position >= 0)] = -MAX_LEVERAGE * 0.75
        
        # Contrarian long with momentum confirmation
        contrarian_long = extreme_short & (rsi < 40) & (macd_hist > 0)
        position[contrarian_long & (position <= 0)] = MAX_LEVERAGE * 0.75
    
    # Apply volatility scaling
    high_vol = vol_factor > vol_factor.quantile(0.85)
    low_vol = vol_factor < vol_factor.quantile(0.15)
    position[high_vol] = position[high_vol] * 0.6
    position[low_vol & (position.abs() > 1.0)] = position[low_vol & (position.abs() > 1.0)] * 1.2
    
    # Implement minimum 12-hour holding period
    position_changed = position.diff().ne(0)
    recent_change = position_changed.rolling(12).max().astype(bool)
    position[recent_change] = position[recent_change].shift(12).ffill()
    
    # Ensure we're not completely neutral
    neutral_mask = (position.abs() < 0.1) & ~neutral_zone
    position[neutral_mask & (ema_fast > ema_slow)] = MAX_LEVERAGE * 0.25
    position[neutral_mask & (ema_fast < ema_slow)] = -MAX_LEVERAGE * 0.25
    
    # Final clipping
    position = position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)
    
    return position


# EVOLVE-BLOCK-END


def run_experiment(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Run multi-asset portfolio backtest.

    Args:
        data: Dict of {asset_name: DataFrame} with OHLCV data

    Returns:
        Dict of {asset_name: result_DataFrame}
    """
    results = {}

    for asset_name, df in data.items():
        print(f"  Running {asset_name} backtest...")

        # Calculate position targets
        position_target = calculate_simple_signals(df)

        # Capital allocation for this asset
        weight = CAPITAL_ALLOCATION[asset_name]
        init_cash = 10000.0 * weight

        # Create orders DataFrame: target position at each bar
        # Use TargetPercent to maintain continuous position
        orders = position_target / MAX_LEVERAGE  # Convert to percentage (e.g., 3.0 → 1.0 = 100%)

        # Run backtest
        portfolio = vbt.Portfolio.from_orders(
            close=df['close'],
            size=orders,
            size_type='targetpercent',
            fees=0.0002,  # 0.02% maker fees
            init_cash=init_cash,
            freq='1h',
            direction='both'  # Allow long and short
        )

        # Build result DataFrame
        result_df = df.copy()
        result_df['position_target'] = position_target

        # Get portfolio metrics (these are Series aligned with index)
        result_df['portfolio_value'] = portfolio.value()
        result_df['returns'] = portfolio.returns()
        result_df['asset_weight'] = weight

        # Position can be computed from orders if needed later
        # For now skip it to avoid VectorBT object conversion issues

        results[asset_name] = result_df

    return results