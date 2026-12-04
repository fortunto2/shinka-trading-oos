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
def calculate_simple_signals(df: pd.DataFrame) -> pd.Series:
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    import vectorbt as vbt
    import numpy as np

    # Volatility-normalized parameters
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = (atr_pct / atr_pct.rolling(50).mean()).clip(0.5, 2.0)
    
    # Core momentum indicators
    ema8 = vbt.MA.run(close, 8, ewm=True).ma
    ema21 = vbt.MA.run(close, 21, ewm=True).ma
    return_5 = close.pct_change(5)
    return_10 = close.pct_change(10)
    
    # Divergence detection
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    price_high = close.rolling(10).max()
    price_low = close.rolling(10).min()
    obv_high = obv.rolling(10).max()
    obv_low = obv.rolling(10).min()
    bull_divergence = (close < price_low) & (obv > obv_low)
    bear_divergence = (close > price_high) & (obv < obv_high)
    
    # Adaptive thresholds
    trend_strength = (ema8 - ema21).abs() / close
    hysteresis_base = 0.002 * vol_factor
    overbought_base = 0.10 * vol_factor
    oversold_base = -0.10 * vol_factor
    
    # Signal calculations
    trend_up = ema8 > ema21
    trend_down = ema8 < ema21
    strong_bull = trend_strength > hysteresis_base
    strong_bear = trend_strength < -hysteresis_base
    price_distance = (close - ema21) / ema21
    overbought = price_distance > overbought_base
    oversold = price_distance < oversold_base
    
    # Volume confirmation with asset adaptation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * (1.8 - 0.3*vol_factor)  # More sensitive in quiet markets
    vol_dry = volume < vol_ma * 0.6
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma
    
    # RSI with volatility-adjusted thresholds
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_overbought = rsi > 65
    rsi_oversold = rsi < 35
    
    # Initialize signal strength
    signal_strength = pd.Series(0, index=close.index)
    
    # Long signals (max 3.0)
    signal_strength[trend_up] += 1
    signal_strength[strong_bull] += 1
    signal_strength[vol_surge & obv_rising] += 1.5
    signal_strength[bull_divergence] += 1
    signal_strength[return_5 > 0] += 0.5
    signal_strength[rsi_oversold] += 0.5
    
    # Short signals (min -3.0)
    signal_strength[trend_down] -= 1
    signal_strength[strong_bear] -= 1
    signal_strength[vol_surge & obv_falling] -= 1.5
    signal_strength[bear_divergence] -= 1
    signal_strength[return_5 < 0] -= 0.5
    signal_strength[rsi_overbought] -= 0.5
    
    # Create base position
    position = signal_strength.copy()
    
    # Position scaling tiers
    position[signal_strength >= 3.5] = 3.0
    position[signal_strength.between(2.5, 3.49)] = 2.5
    position[signal_strength.between(1.5, 2.49)] = 1.5
    position[signal_strength.between(0.5, 1.49)] = 1.0
    position[signal_strength.between(-0.5, 0.49)] = 0
    position[signal_strength.between(-1.49, -0.5)] = -1.0
    position[signal_strength.between(-2.49, -1.5)] = -1.5
    position[signal_strength.between(-3.49, -2.5)] = -2.5
    position[signal_strength <= -3.5] = -3.0
    
    # Hysteresis protection (expand neutral zone)
    neutral_zone = trend_strength.abs() < (hysteresis_base * 0.7)
    position[neutral_zone] = position.shift(1)[neutral_zone]
    
    # Profit Protection Mechanism
    lookback = (10 * vol_factor).astype(int).clip(5, 20)
    for i in range(len(position)):
        if i < 5: continue
        lb = lookback.iloc[i]
        if position.iloc[i] > 0:  # Long position
            recent_high = high.iloc[i-lb:i].max()
            atr_val = atr.iloc[i]
            if close.iloc[i] < recent_high - 2.5 * atr_val:
                position.iloc[i] = max(position.iloc[i] - 1.0, position.iloc[i]/2)
        elif position.iloc[i] < 0:  # Short position
            recent_low = low.iloc[i-lb:i].min()
            atr_val = atr.iloc[i]
            if close.iloc[i] > recent_low + 2.5 * atr_val:
                position.iloc[i] = min(position.iloc[i] + 1.0, position.iloc[i]/2)
    
    # Funding rate enhancements
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_threshold = 0.0001
        
        # Only act on sustained funding extremes
        extreme_long = (funding > funding_threshold) & (funding > funding_ma)
        extreme_short = (funding < -funding_threshold) & (funding < funding_ma)
        
        position[(extreme_long & position.gt(0))] *= 0.4
        position[(extreme_short & position.lt(0))] *= 0.4
        
        position[(extreme_long & position.le(0) & (return_5 > 0))] = -0.5
        position[(extreme_short & position.ge(0) & (return_5 < 0))] = 0.5
    
    # Volatility-based cap
    high_vol = vol_factor > 1.8
    position[high_vol] = position[high_vol] * 0.4
    
    low_vol = vol_factor < 0.5
    position[low_vol] = position[low_vol] * 1.2
    
    # Final clamp and clean
    position = position.clip(-3.0, 3.0).ffill().fillna(0)
    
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