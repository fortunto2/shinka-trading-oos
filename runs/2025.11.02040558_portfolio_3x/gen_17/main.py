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
    Calculate adaptive position signals with asset-specific volatility tuning.
    
    Key improvements:
    1. Volatility-based asset classification (BTC=low, ETH=medium, SOL=high)
    2. Asset-specific parameter tuning for each volatility profile
    3. Enhanced funding rate analysis with price confirmation
    4. Multi-tiered position sizing based on signal strength
    5. Adaptive minimum holding periods to reduce fees
    
    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Asset classification by volatility profile (using longer lookback)
    atr = vbt.ATR.run(high, low, close, window=28).atr  # Longer window for stability
    atr_pct = atr / close
    avg_atr_pct = atr_pct.rolling(100).mean().mean()  # Smoothed average volatility
    
    # Classify asset based on volatility profile
    if avg_atr_pct < 0.015:  # Low volatility (BTC)
        obv_period = 40
        funding_std_mult = 2.2
        strong_zone = 1.8
        neutral_zone = 0.7
        funding_weight = 0.8
        min_hold_bars = 24
        price_confirmation = 0.008  # 0.8% price confirmation
    elif avg_atr_pct < 0.025:  # Medium volatility (ETH)
        obv_period = 30
        funding_std_mult = 2.0
        strong_zone = 1.5
        neutral_zone = 0.5
        funding_weight = 1.0
        min_hold_bars = 18
        price_confirmation = 0.012  # 1.2% price confirmation
    else:  # High volatility (SOL)
        obv_period = 20
        funding_std_mult = 1.8
        strong_zone = 1.2
        neutral_zone = 0.3
        funding_weight = 1.2
        min_hold_bars = 12
        price_confirmation = 0.020  # 2.0% price confirmation

    # 2. Core indicators with asset-specific parameters
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_period)) / obv_period
    obv_slope_smooth = obv_slope.ewm(span=12).mean()
    
    price_slope = (close - close.shift(obv_period)) / obv_period
    price_slope_smooth = price_slope.ewm(span=12).mean()
    
    # Divergence detection with minimum price move
    min_price_move = 0.015 * (1.5 if avg_atr_pct > 0.02 else 1.0)  # Adjust for volatility
    price_range = (close.rolling(obv_period).max() - close.rolling(obv_period).min()) / close
    bullish_div = (obv_slope_smooth > 0) & (price_slope_smooth < 0) & (price_range > min_price_move)
    bearish_div = (obv_slope_smooth < 0) & (price_slope_smooth > 0) & (price_range > min_price_move)
    
    # Volume confirmation with asset-specific thresholds
    vol_ma = volume.rolling(24).mean()
    vol_surge = volume > vol_ma * (1.8 if avg_atr_pct > 0.02 else 1.5)
    vol_weak = volume < vol_ma * 0.6

    # Funding analysis with asset-specific thresholds
    funding_ma = funding_rate.rolling(36).mean()  # Longer window for stability
    funding_std = funding_rate.rolling(36).std()
    funding_extreme_long = funding_rate > (funding_ma + funding_std_mult * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - funding_std_mult * funding_std)
    
    # Enhanced funding signals with price confirmation
    price_ma = close.ewm(span=24).mean()
    price_above_ma = close > price_ma * (1 + price_confirmation)
    price_below_ma = close < price_ma * (1 - price_confirmation)
    
    funding_signal_long = funding_extreme_long & price_above_ma
    funding_signal_short = funding_extreme_short & price_below_ma
    
    # EMA trend with asset-specific periods
    ema_fast = close.ewm(span=int(obv_period*0.3)).mean()
    ema_slow = close.ewm(span=int(obv_period*0.8)).mean()
    price_trend_bull = ema_fast > ema_slow
    price_trend_bear = ema_fast < ema_slow
    
    # Momentum strength (normalized by asset volatility)
    momentum_ratio = ema_fast / ema_slow
    momentum_strength = (momentum_ratio - 1).abs() / avg_atr_pct

    # 3. Composite signal with asset-specific weighting
    obv_signal = pd.Series(0.0, index=df.index)
    obv_signal[bullish_div] = 1.2
    obv_signal[bearish_div] = -1.2
    
    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_signal_long] = -1.8 * funding_weight
    funding_signal[funding_signal_short] = 1.8 * funding_weight
    
    price_signal = pd.Series(0.0, index=df.index)
    price_signal[price_trend_bull] = 1.0
    price_signal[price_trend_bear] = -1.0
    
    # Combined signal (normalized by volatility for consistent interpretation)
    raw_signal = (obv_signal + funding_signal + price_signal) / (1 + avg_atr_pct * 50)

    # 4. Adaptive hysteresis with minimum holding period
    position = pd.Series(0.0, index=df.index)
    last_signal_change = -min_hold_bars  # Initialize to allow immediate position
    
    # Dynamic zones based on volatility
    vol_factor = atr_pct / atr_pct.rolling(100).mean()
    adj_strong_zone = strong_zone * vol_factor.clip(0.7, 1.3)
    adj_neutral_zone = neutral_zone * vol_factor.clip(0.7, 1.3)
    
    for i in range(1, len(df)):
        # Enforce minimum holding period
        if i - last_signal_change < min_hold_bars:
            position.iloc[i] = position.iloc[i-1]
            continue
            
        signal_val = raw_signal.iloc[i]
        
        # Strong signals (3.0 or -3.0)
        if signal_val > adj_strong_zone.iloc[i]:
            new_pos = 3.0
        elif signal_val < -adj_strong_zone.iloc[i]:
            new_pos = -3.0
            
        # Moderate signals (1.8 or -1.8)
        elif signal_val > adj_neutral_zone.iloc[i]:
            new_pos = 1.8
        elif signal_val < -adj_neutral_zone.iloc[i]:
            new_pos = -1.8
            
        # Neutral zone - maintain position
        else:
            new_pos = position.iloc[i-1]
            
        # Only update if position changes significantly
        if abs(new_pos - position.iloc[i-1]) > 0.3:
            position.iloc[i] = new_pos
            last_signal_change = i
        else:
            position.iloc[i] = position.iloc[i-1]
    
    # 5. Position scaling and volatility management
    # Volume multiplier (stronger for volatile assets)
    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.4 if avg_atr_pct > 0.02 else 1.2
    vol_multiplier[vol_weak] = 0.6
    position = position * vol_multiplier
    
    # Momentum scaling (more aggressive for strong signals)
    momentum_factor = 1 + (momentum_strength / momentum_strength.rolling(100).quantile(0.8)).clip(0, 1.2)
    position = position * momentum_factor
    
    # Volatility reduction (smoother transitions)
    high_vol = atr_pct > atr_pct.rolling(100).quantile(0.85)
    vol_reduction = 1 - (atr_pct / atr_pct.rolling(100).quantile(0.95)).clip(0, 0.4)
    position = position * vol_reduction
    
    # Final clipping and smoothing
    position = position.ewm(span=3).mean().clip(-3.0, 3.0)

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