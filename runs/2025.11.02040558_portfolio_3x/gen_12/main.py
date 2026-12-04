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
    Calculate adaptive position signals with asset-specific parameters.
    
    Key improvements:
    1. Volatility-based asset classification
    2. Dynamic hysteresis zones
    3. Multi-indicator confirmation
    4. Position scaling with momentum and volatility
    5. Minimum holding periods to reduce fees
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Asset classification by volatility profile
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()
    
    if avg_atr_pct < 0.015:  # Low volatility (BTC)
        obv_period = 40
        ema_fast_span = 15
        ema_slow_span = 60
        strong_zone = 1.8
        neutral_zone = 0.7
        funding_weight = 0.8
        min_hold_bars = 24  # 24 hours
    elif avg_atr_pct < 0.025:  # Medium volatility (ETH)
        obv_period = 30
        ema_fast_span = 12
        ema_slow_span = 50
        strong_zone = 1.5
        neutral_zone = 0.5
        funding_weight = 1.0
        min_hold_bars = 18  # 18 hours
    else:  # High volatility (SOL)
        obv_period = 20
        ema_fast_span = 10
        ema_slow_span = 40
        strong_zone = 1.2
        neutral_zone = 0.3
        funding_weight = 1.2
        min_hold_bars = 12  # 12 hours

    # 2. Core indicators
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_period)) / obv_period
    obv_slope_smooth = obv_slope.ewm(span=10).mean()
    
    price_slope = (close - close.shift(obv_period)) / obv_period
    price_slope_smooth = price_slope.ewm(span=10).mean()
    
    # Divergence detection
    min_price_move = 0.015
    price_range = (close.rolling(obv_period).max() - close.rolling(obv_period).min()) / close
    bullish_div = (obv_slope_smooth > 0) & (price_slope_smooth < 0) & (price_range > min_price_move)
    bearish_div = (obv_slope_smooth < 0) & (price_slope_smooth > 0) & (price_range > min_price_move)
    
    # Volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.8
    vol_weak = volume < vol_ma * 0.6
    
    # Funding analysis
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    funding_extreme_long = funding_rate > (funding_ma + 2.5 * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - 2.5 * funding_std)
    
    # EMA trend
    ema_fast = close.ewm(span=ema_fast_span).mean()
    ema_slow = close.ewm(span=ema_slow_span).mean()
    price_trend_bull = ema_fast > ema_slow
    price_trend_bear = ema_fast < ema_slow
    momentum_strength = (ema_fast / ema_slow).abs()

    # 3. Composite signal
    obv_signal = pd.Series(0.0, index=df.index)
    obv_signal[bullish_div] = 1.2
    obv_signal[bearish_div] = -1.2
    
    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_extreme_long] = -1.8 * funding_weight
    funding_signal[funding_extreme_short] = 1.8 * funding_weight
    
    price_signal = pd.Series(0.0, index=df.index)
    price_signal[price_trend_bull] = 1.0
    price_signal[price_trend_bear] = -1.0
    
    raw_signal = obv_signal + funding_signal + price_signal
    
    # 4. Adaptive hysteresis with holding period
    position = pd.Series(0.0, index=df.index)
    last_signal_change = 0
    
    # Dynamic zones based on volatility
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    adj_strong_zone = strong_zone * np.clip(vol_factor, 0.8, 1.2)
    adj_neutral_zone = neutral_zone * np.clip(vol_factor, 0.8, 1.2)
    
    for i in range(1, len(df)):
        # Check if enough time has passed since last signal change
        if i - last_signal_change < min_hold_bars:
            position.iloc[i] = position.iloc[i-1]
            continue
            
        signal_val = raw_signal.iloc[i]
        
        # Strong signals
        if signal_val > adj_strong_zone.iloc[i]:
            new_pos = 3.0
        elif signal_val < -adj_strong_zone.iloc[i]:
            new_pos = -3.0
            
        # Moderate signals
        elif signal_val > adj_neutral_zone.iloc[i]:
            new_pos = 1.5
        elif signal_val < -adj_neutral_zone.iloc[i]:
            new_pos = -1.5
            
        # Neutral zone - maintain position
        else:
            new_pos = position.iloc[i-1]
            
        # Only update if position changes
        if new_pos != position.iloc[i-1]:
            position.iloc[i] = new_pos
            last_signal_change = i
        else:
            position.iloc[i] = position.iloc[i-1]
    
    # 5. Position scaling
    # Volume multiplier
    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.4
    vol_multiplier[vol_weak] = 0.6
    position = position * vol_multiplier
    
    # Momentum scaling
    momentum_factor = momentum_strength / momentum_strength.rolling(50).quantile(0.8)
    momentum_factor = momentum_factor.clip(0.6, 1.8)
    position = position * momentum_factor
    
    # Volatility reduction
    high_vol = atr_pct > atr_pct.rolling(50).quantile(0.85)
    position[high_vol] = position[high_vol] * 0.65
    
    return position.clip(-3.0, 3.0)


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