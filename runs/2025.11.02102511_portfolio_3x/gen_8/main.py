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
    Adaptive Volume-Trend Filter Strategy - Multi-Asset Always-In Portfolio.
    
    This strategy uses a dynamic, volume-adaptive approach to trend detection
    that responds to changing market conditions without fixed parameters.
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # 1. Calculate adaptive volatility regime
    returns = close.pct_change()
    vol_short = returns.rolling(10).std()
    vol_long = returns.rolling(50).std()
    vol_regime = vol_short / vol_long  # >1 = high volatility, <1 = low volatility
    
    # 2. Adaptive volume-weighted moving average
    # Adjust smoothing based on volatility and volume
    vol_normalized = volume / volume.rolling(20).mean()
    vol_impact = np.minimum(vol_normalized, 3)  # Cap volume impact
    adaptive_alpha = 0.1 + 0.2 * (1 - vol_regime.clip(0, 2)/2)  # More responsive in low vol
    adaptive_alpha = adaptive_alpha * vol_impact.clip(0.5, 2)   # Boost with volume
    adaptive_alpha = adaptive_alpha.clip(0.05, 0.5)  # Bounds
    
    # Compute adaptive EMA
    adaptive_ema = pd.Series(index=close.index, dtype=float)
    adaptive_ema.iloc[0] = close.iloc[0]
    for i in range(1, len(close)):
        alpha = adaptive_alpha.iloc[i]
        adaptive_ema.iloc[i] = alpha * close.iloc[i] + (1 - alpha) * adaptive_ema.iloc[i-1]
    
    # 3. Multi-timeframe trend consensus
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()
    
    # Trend scores at different timeframes
    trend_score_8 = (ema_8 / ema_21) - 1
    trend_score_21 = (ema_21 / ema_50) - 1
    trend_score_adaptive = (close / adaptive_ema) - 1
    
    # Combined trend strength (weighted average)
    combined_trend = (2*trend_score_adaptive + 1.5*trend_score_8 + trend_score_21) / 4.5
    
    # 4. Volume confirmation with decay
    obv = vbt.OBV.run(close, volume).obv
    obv_velocity = obv.diff(5) / 5  # 5-period velocity
    obv_acceleration = obv_velocity.diff(3) / 3  # 3-period acceleration
    
    # Volume surge detection (with exponential decay)
    vol_ma = volume.rolling(20).mean()
    vol_ratio = volume / vol_ma
    vol_decay = np.exp(-np.arange(len(volume))/20)[::-1]  # Exponential decay weights
    vol_surges = (vol_ratio > 1.5) & (vol_decay > 0.1)
    
    # 5. Momentum confirmation
    momentum_fast = close.pct_change(3)
    momentum_medium = close.pct_change(10)
    momentum_consensus = (momentum_fast + momentum_medium/2) / 1.5
    
    # 6. Trend exhaustion detection using fractals
    # Local maxima/minima detection
    def find_fractals(series, n=5):
        highs = (series.rolling(n, center=True).max() == series).astype(int)
        lows = (series.rolling(n, center=True).min() == series).astype(int)
        return highs, lows
    
    fractal_highs, fractal_lows = find_fractals(high)
    fractal_signals = fractal_highs * -1 + fractal_lows * 1
    
    # 7. Funding rate adjustment (if available)
    funding_adjustment = pd.Series(1.0, index=close.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Contrarian adjustment - reduce longs when funding is extremely positive
        extreme_long = funding > 0.0001
        extreme_short = funding < -0.0001
        funding_adjustment[extreme_long] = 0.7
        funding_adjustment[extreme_short] = 1.3
    
    # 8. Position calculation using composite scoring
    # Base signal from trend strength
    base_signal = combined_trend.copy()
    
    # Apply volume confirmation
    volume_confirmed = (obv_velocity > 0) & (obv_acceleration > 0)
    volume_negative = (obv_velocity < 0) & (obv_acceleration < 0)
    
    # Momentum filter
    momentum_positive = momentum_consensus > 0.001  # 0.1% threshold
    momentum_negative = momentum_consensus < -0.001
    
    # Fractal exhaustion filter
    not_exhausted_long = fractal_signals >= 0
    not_exhausted_short = fractal_signals <= 0
    
    # Composite score calculation
    long_score = pd.Series(0.0, index=close.index)
    short_score = pd.Series(0.0, index=close.index)
    
    # Weight different factors
    long_score += np.maximum(combined_trend, 0) * 0.4  # Trend alignment
    long_score += volume_confirmed.astype(int) * 0.3    # Volume confirmation
    long_score += momentum_positive.astype(int) * 0.2   # Momentum
    long_score += not_exhausted_long.astype(int) * 0.1  # No exhaustion
    
    short_score += np.maximum(-combined_trend, 0) * 0.4
    short_score += volume_negative.astype(int) * 0.3
    short_score += momentum_negative.astype(int) * 0.2
    short_score += not_exhausted_short.astype(int) * 0.1
    
    # Normalize scores to 0-1 range
    long_score = long_score.clip(0, 1)
    short_score = short_score.clip(0, 1)
    
    # 9. Leverage scaling based on confidence and volatility
    # Confidence = difference between long and short scores
    confidence = (long_score - short_score).abs()
    
    # Volatility adjustment (reduce leverage in high volatility)
    vol_adjustment = 1 / np.maximum(vol_regime, 0.5)  # Reduce in high vol
    vol_adjustment = vol_adjustment.clip(0.5, 1.5)
    
    # 10. Final position calculation
    raw_position = (long_score - short_score) * MAX_LEVERAGE
    
    # Apply adjustments
    position = raw_position * confidence  # Scale by confidence
    position = position * vol_adjustment  # Scale by volatility
    position = position * funding_adjustment  # Apply funding adjustment
    
    # Apply minimum hold time filter to reduce flipping
    # Use a state machine to enforce minimum holding periods
    min_hold = 12  # Minimum 12 periods holding
    final_position = pd.Series(0.0, index=close.index)
    holding_counter = 0
    last_position = 0.0
    
    for i in range(len(position)):
        current_pos = position.iloc[i]
        
        # If we're already holding a position, keep holding
        if holding_counter > 0:
            final_position.iloc[i] = last_position
            holding_counter -= 1
        else:
            # Check if we should initiate a new position
            if abs(current_pos) > 1.0:  # Only take significant positions
                final_position.iloc[i] = current_pos
                last_position = current_pos
                holding_counter = min_hold - 1
            else:
                final_position.iloc[i] = last_position  # Hold previous position
    
    # Forward fill any remaining NaNs and clip
    final_position = final_position.fillna(method='ffill').fillna(0)
    final_position = final_position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)
    
    return final_position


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

        # Ensure datetime index for resample() operations
        # (In case LLM tries to use multi-timeframe analysis)
        if 'datetime' in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            df = df.copy()
            df['datetime'] = pd.to_datetime(df['datetime'])
            df.set_index('datetime', inplace=True)

        # Calculate position targets
        position_target = calculate_simple_signals(df)

        # Capital allocation for this asset
        weight = CAPITAL_ALLOCATION[asset_name]
        init_cash = 10000.0 * weight

        # Create orders DataFrame: target position at each bar
        # Use TargetPercent to maintain continuous position
        orders = position_target / MAX_LEVERAGE  # Convert to percentage (e.g., 3.0 → 1.0 = 100%)

        # Realistic trading costs (60% limit orders, 40% market orders)
        #
        # FEES (maker/taker mix):
        # - Maker (limit): 0.02%
        # - Taker (market): 0.05%
        # - Weighted: 0.60*0.02% + 0.40*0.05% = 0.032%
        #
        # SLIPPAGE (asset-specific):
        # - BTC: 0.60*0.005% + 0.40*0.03% = 0.015% (highest liquidity)
        # - ETH: 0.60*0.01% + 0.40*0.05% = 0.026% (medium liquidity)
        # - SOL: 0.60*0.02% + 0.40*0.08% = 0.044% (lower liquidity)

        weighted_fee = 0.00032  # 0.032% (60% maker, 40% taker)

        slippage_map = {
            'BTC': 0.00015,
            'ETH': 0.00026,
            'SOL': 0.00044,
        }
        asset_slippage = slippage_map.get(asset_name, 0.0003)

        # Run backtest
        portfolio = vbt.Portfolio.from_orders(
            close=df['close'],
            size=orders,
            size_type='targetpercent',
            fees=weighted_fee,
            slippage=asset_slippage,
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