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
    """
    Calculate enhanced volume and funding rate driven position signal
    with MACD momentum confirmation and adaptive volatility scaling.

    This strategy focuses on:
    1. Strong MACD integration for momentum verification
    2. Adaptive hysteresis buffers scaled by ATR volatility
    3. Volatility scaling using quartile system with quadratic amplification
    4. Enhanced funding rate signals with dynamic thresholds
    5. Position holding optimized per asset volatility

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # Calculate volatility profile
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_norm = atr / close
    avg_atr_pct = atr_norm.mean()
    
    # Determine asset type based on volatility
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03

    # MACD Integration (12, 26, 9 standard)
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_line = macd.macd
    signal_line = macd.signal
    hist = macd_line - signal_line

    # Multi-timeframe Momentum with MACD enhancement
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()
    
    # Add EMA slope for stronger trend confirmation
    slope_period = 10 if is_sol else 12
    ema_8_slope = ema_8.diff(slope_period)
    ema_21_slope = ema_21.diff(slope_period)
    ema_50_slope = ema_50.diff(slope_period)
    
    # Enhanced trend confirmation with MACD momentum
    price_trend_bull = (
        (ema_8 > ema_21) &
        (ema_21 > ema_50) &
        (ema_8_slope > 0) &
        (ema_21_slope > 0) &
        (emadiff > 0) &  # MACD histogram increasing
        (macd_line > 0)  # MACD above zero
    )
    
    price_trend_bear = (
        (ema_8 < ema_21) &
        (ema_21 < ema_50) &
        (ema_8_slope < 0) &
        (ema_21_slope < 0) &
        (hist < 0) &  # MACD histogram decreasing
        (macd_line < 0)  # MACD below zero
    )
    
    # Volatility scaling using quartile system (quadratic relationship)
    vol_q1 = atr_norm.rolling(100).quantile(0.25)
    vol_q3 = atr_norm.rolling(100).quantile(0.75)
    vol_factor = ((atr_norm - vol_q1) / (vol_q3 - vol_q1)) ** 2
    vol_factor = vol_factor.fillna(0).clip(0, 2) + 0.5  # 0.5 to 2.5 range
    
    # Adaptive Hysteresis Bands based on ATR (15% of normalized ATR)
    hysteresis_percent = 0.15
    hysteresis_buffer = atr_norm * hysteresis_percent
    
    # Enhanced Funding Rate Analysis with dynamic thresholds
    std_window = 36 if is_sol else 24
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(std_window).std()
    
    # Scale thresholds by volatility
    std_factor = 1.5 + (vol_factor * 0.5 if is_sol else vol_factor * 0.3)
    funding_extreme_long = funding_rate > (funding_ma + funding_std * std_factor)
    funding_extreme_short = funding_rate < (funding_ma - funding_std * std_factor)
    
    # Composite Signal Generation
    obv = vbt.OBV.run(close, volume).obv
    obv_ema = obv.ewm(span=20).mean()
    
    # Calculate OBV divergence
    obv_positive = (obv > obv_ema) & (obv.shift(1) <= obv_ema.shift(1))
    obv_negative = (obv < obv_ema) & (obv.shift(1) >= obv_ema.shift(1))
    
    # Final signal calculation
    bull_signals = price_trend_bull.astype(int) + obv_positive.astype(int) + ~funding_extreme_short.astype(int)
    bear_signals = price_trend_bear.astype(int) + obv_negative.astype(int) + ~funding_extreme_long.astype(int)
    
    raw_signal = bull_signals - bear_signals

    # Position mapping with adaptive hysteresis
    buy_band = 1.0 + hysteresis_buffer
    sell_band = -1.0 - hysteresis_buffer
    
    position = pd.Series(0.0, index=df.index)
    
    # State machine with hysteresis
    position[(raw_signal > buy_band)] = 3.0
    position[(raw_signal < sell_band)] = -3.0
    position[(raw_signal <= buy_band) & (raw_signal >= sell_band)] = position.shift(1)
    
    # Position holding per asset volatility
    min_hold_period = 24 if (is_btc or is_eth) else 8
    position_changed = position.diff().abs() > 0
    hold_mask = position_changed.rolling(min_hold_period).sum() > 0
    position = position.where(hold_mask, position.shift(1))
    
    # Volatility-based position scaling (quadratic protection)
    position = position / vol_factor
    
    # Final clipping
    position = position.clip(-3.0, 3.0)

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