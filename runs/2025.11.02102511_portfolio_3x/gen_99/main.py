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

    # 1. Asset-specific parameter tuning based on historical success
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        hysteresis_band = 0.0035  # Optimized for balance between sensitivity and stability
        min_hold_periods = 12     # Reduced slightly to capture intraday moves
        vol_surge_threshold = 1.5  # Lower threshold for BTC's clear volume signals
        trend_strength_threshold = 2.0  # Higher threshold for BTC trend confirmation
        volatility_adjustment = 0.85  # Slightly higher for BTC's liquidity
        exhaustion_threshold = 0.15  # Standard level
    elif avg_price > 1000:  # ETH
        hysteresis_band = 0.005
        min_hold_periods = 14
        vol_surge_threshold = 1.7
        trend_strength_threshold = 1.7
        volatility_adjustment = 0.8
        exhaustion_threshold = 0.14
    else:  # SOL
        hysteresis_band = 0.0065
        min_hold_periods = 15
        vol_surge_threshold = 1.8
        trend_strength_threshold = 1.5
        volatility_adjustment = 0.85
        exhaustion_threshold = 0.13

    # 2. Core trend indicators with enhanced responsiveness
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    ema_trend = close.ewm(span=50).mean()  # Longer-term trend filter

    # EMA difference normalized by price with dynamic hysteresis
    ema_diff = (ema_fast - ema_slow) / close
    ema_bullish = (ema_diff > hysteresis_band)
    ema_bearish = (ema_diff < -hysteresis_band)

    # 3. Volume confirmation with OBV derivative
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_threshold
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma
    obv_momentum = obv.diff() > 0  # OBV acceleration

    # 4. Advanced momentum confirmation
    rsi = vbt.RSI.run(close, window=14).rsi
    macd = vbt.MACD.run(close, 12, 26, 9)
    
    # Asset-specific RSI bands for optimal signal generation
    if avg_price > 10000:  # BTC
        rsi_bullish = (rsi > 45) & (rsi < 75)  # Wider range to capture strong BTC trends
        rsi_bearish = (rsi < 55) & (rsi > 25)
    else:  # ETH/SOL
        rsi_bullish = (rsi > 50) & (rsi < 70)  # Tighter range for more precise signals
        rsi_bearish = (rsi < 50) & (rsi > 30)

    macd_bullish = macd.hist > 0
    macd_bearish = macd.hist < 0

    # 5. Calculate enhanced trend confidence score (0-4 scale)
    trend_score = pd.Series(0.0, index=df.index)

    # Base score for EMA crossover
    trend_score[ema_bullish] = 1.0
    trend_score[ema_bearish] = 1.0

    # Volume confirmation adds 1 point
    trend_score[ema_bullish & vol_surge & obv_rising] += 1.0
    trend_score[ema_bearish & vol_surge & obv_falling] += 1.0

    # Momentum confirmation adds 0.5 points each
    trend_score[ema_bullish & rsi_bullish] += 0.5
    trend_score[ema_bearish & rsi_bearish] += 0.5
    trend_score[ema_bullish & macd_bullish] += 0.5
    trend_score[ema_bearish & macd_bearish] += 0.5

    # Additional confirmation for strongest signals
    trend_score[ema_bullish & obv_momentum & (close > ema_trend)] += 0.5
    trend_score[ema_bearish & ~obv_momentum & (close < ema_trend)] += 0.5

    # 6. Position calculation with graduated leverage based on confidence
    position = pd.Series(0.0, index=df.index)

    # Define hysteresis zones for more robust positioning
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = ~strong_bull & ~strong_bear

    # Bullish positions scaled by confidence (max 4 points  full leverage)
    position[strong_bull] = np.minimum(trend_score[strong_bull] * (MAX_LEVERAGE / 4.0), MAX_LEVERAGE)

    # Bearish positions scaled by confidence
    position[strong_bear] = -np.minimum(trend_score[strong_bear] * (MAX_LEVERAGE / 4.0), MAX_LEVERAGE)

    # Forward fill neutral zones to prevent whipsaws with carry-over logic
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # 7. Enhanced volatility regime adjustment with smoother transitions
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Continuous volatility scaling function
    vol_scale = np.maximum(0.6, 1.0 - 0.4 * np.minimum(vol_factor, 2.0)/2.0)
    position = position * vol_scale * volatility_adjustment

    # 8. Funding rate contrarian signals with enhanced thresholds
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        
        # Dynamic thresholds based on recent funding behavior
        extreme_long = funding > (funding_ma + 1.5 * funding_std)
        extreme_short = funding < (funding_ma - 1.5 * funding_std)

        # Contrarian adjustment with strength consideration
        position[extreme_long & (trend_score < trend_strength_threshold)] = -MAX_LEVERAGE * 0.8
        position[extreme_short & (trend_score < trend_strength_threshold)] = MAX_LEVERAGE * 0.8

    # 9. Trend exhaustion protection with dynamic thresholds
    distance_from_ema = (close - ema_slow) / ema_slow
    
    # Asset-specific exhaustion handling
    if avg_price > 10000:  # BTC
        overbought = distance_from_ema > (exhaustion_threshold * 1.2)  # Higher threshold
        oversold = distance_from_ema < -(exhaustion_threshold * 1.2)
    else:
        overbought = distance_from_ema > exhaustion_threshold
        oversold = distance_from_ema < -exhaustion_threshold

    # Gradual position reduction rather than binary cutoff
    exhaustion_factor = np.where(overbought, 0.7, np.where(oversold, 0.7, 1.0))
    position = position * exhaustion_factor

    # 10. Enhanced minimum hold mechanism with intelligent state tracking
    final_position = pd.Series(0.0, index=df.index)
    current_position = 0.0
    hold_counter = 0

    # Vectorized approach for better performance
    significant_change = (position.diff().abs() > 0.7) & (position.abs() > 0.5)
    
    for i in range(len(position)):
        if hold_counter > 0:
            final_position.iloc[i] = current_position
            hold_counter -= 1
        else:
            target_pos = position.iloc[i]
            # Allow changes only for significant moves or when exiting positions
            if abs(target_pos) > 0.5 and (abs(target_pos - current_position) > 0.7 or current_position == 0):
                current_position = target_pos
                hold_counter = min_hold_periods - 1
                final_position.iloc[i] = current_position
            else:
                final_position.iloc[i] = current_position

    # 11. Final alignment with primary trend for residual positions
    primary_trend_up = close > ema_trend
    no_strong_signal = abs(position) <= 0.5
    
    # Only apply during non-holding periods
    apply_trend_align = no_strong_signal.copy()
    for i in range(len(apply_trend_align)):
        if hold_counter > 0:
            apply_trend_align.iloc[i] = False
            
    final_position[apply_trend_align & primary_trend_up] = MAX_LEVERAGE * 0.6
    final_position[apply_trend_align & ~primary_trend_up] = -MAX_LEVERAGE * 0.6

    # Clip to leverage limits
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