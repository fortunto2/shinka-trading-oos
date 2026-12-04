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
    Calculate simple always-in position signal.

    Returns position target from -3.0 to +3.0 based on:
    - Price momentum
    - Volatility

    Args:
        df: DataFrame with OHLCV data

    Returns:
        Series with position targets
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # Core trend indicators
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    
    # Calculate normalized trend difference (percentage-based)
    trend_diff = (ema_fast - ema_slow) / close
    
    # Volatility measurement using VectorBT's ATR
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # Adaptive hysteresis threshold based on volatility (0.4% base, scaled by volatility)
    hysteresis_threshold = 0.004 * vol_factor
    
    # Momentum indicator (RSI)
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bullish = rsi > 55
    rsi_bearish = rsi < 45
    
    # Volume indicator (OBV)
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    
    # Funding rate analysis (crypto-specific)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_extreme_long = funding > 0.0001
        funding_extreme_short = funding < -0.0001
    else:
        funding_extreme_long = pd.Series(False, index=df.index)
        funding_extreme_short = pd.Series(False, index=df.index)

    # Initialize position
    position = pd.Series(0.0, index=df.index)
    
    # STRONG BULLISH SIGNALS (3x leverage)
    # EMA crossover + RSI confirmation + OBV confirmation
    strong_bullish = (trend_diff > hysteresis_threshold) & rsi_bullish & obv_rising
    position[strong_bullish] = MAX_LEVERAGE
    
    # STRONG BEARISH SIGNALS (-3x leverage)
    # EMA crossover + RSI confirmation
    strong_bearish = (trend_diff < -hysteresis_threshold) & rsi_bearish
    position[strong_bearish] = -MAX_LEVERAGE
    
    # CONTRARIAN SIGNALS (1x leverage - conservative)
    # Extreme long funding + RSI showing weakness
    funding_contrarian_short = funding_extreme_long & (rsi > 60) & strong_bearish
    position[funding_contrarian_short] = -1.0
    
    # Extreme short funding + RSI showing strength
    funding_contrarian_long = funding_extreme_short & (rsi < 40) & strong_bullish
    position[funding_contrarian_long] = 1.0
    
    # NEUTRAL ZONE (hold previous position)
    neutral_zone = (trend_diff >= -hysteresis_threshold) & (trend_diff <= hysteresis_threshold)
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)
    
    # DYNAMIC LEVERAGE SCALING (reduce in high volatility)
    # Reduce leverage when volatility is high (85th percentile)
    high_vol = vol_factor > vol_factor.quantile(0.85)
    position[high_vol] = position[high_vol] * 0.7
    
    # Ensure leverage stays within bounds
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