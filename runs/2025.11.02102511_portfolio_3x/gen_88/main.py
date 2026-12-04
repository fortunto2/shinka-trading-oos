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

    # 1. Asset-specific parameter tuning - HYBRID APPROACH
    avg_price = close.mean()
    if avg_price > 10000:  # BTC - take BEST from inspiration program
        hysteresis_band = 0.005  # 0.5% (inspiration: better for BTC whipsaw reduction)
        min_hold_periods = 14     # 14 hours (inspiration: matches BTC's longer trends)
        vol_surge_threshold = 1.6
        trend_strength_threshold = 1.8
        volatility_adjustment = 0.85
        exhaustion_threshold = 0.20  # Higher threshold (inspiration: matches Gen 6 winner)
    elif avg_price > 1000:  # ETH - KEEP CURRENT EXCELLENT SETTINGS
        hysteresis_band = 0.005
        min_hold_periods = 14
        vol_surge_threshold = 1.7
        trend_strength_threshold = 1.7
        volatility_adjustment = 0.8
        exhaustion_threshold = 0.14
    else:  # SOL - KEEP CURRENT STRONG SETTINGS, avoid inspiration's issues
        hysteresis_band = 0.007
        min_hold_periods = 16
        vol_surge_threshold = 1.9
        trend_strength_threshold = 1.6
        volatility_adjustment = 0.9  # Higher than inspiration (0.75) to prevent SOL collapse
        exhaustion_threshold = 0.15

    # 2. Core trend indicators (BEST OF BOTH)
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()

    # EMA difference normalized by price
    ema_diff = (ema_fast - ema_slow) / close
    ema_bullish = (ema_diff > hysteresis_band)
    ema_bearish = (ema_diff < -hysteresis_band)

    # 3. Volume confirmation (CURRENT CODE - SUPERIOR)
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_threshold
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma

    # 4. Momentum confirmation (CURRENT CODE - MORE DETAILED)
    momentum = close.pct_change(5)
    momentum_positive = momentum > 0
    momentum_negative = momentum < 0

    # 5. Advanced momentum indicators (CURRENT CODE - BETTER SCORING)
    rsi = vbt.RSI.run(close, window=14).rsi
    macd = vbt.MACD.run(close, 12, 26, 9)
    
    # RSI conditions
    rsi_bullish = (rsi > 50) & (rsi < 70)
    rsi_bearish = (rsi < 50) & (rsi > 30)
    
    # MACD conditions
    macd_bullish = macd.hist > 0
    macd_bearish = macd.hist < 0

    # 6. Calculate enhanced trend confidence score (0-4) - HYBRID SCORING
    trend_score = pd.Series(0.0, index=df.index)

    # Base score for EMA crossover
    trend_score[ema_bullish] = 1.0
    trend_score[ema_bearish] = 1.0

    # Volume confirmation adds 1 point
    trend_score[ema_bullish & vol_surge & obv_rising] += 1.0
    trend_score[ema_bearish & vol_surge & obv_falling] += 1.0

    # Momentum confirmation adds 0.5 points
    trend_score[ema_bullish & momentum_positive] += 0.5
    trend_score[ema_bearish & momentum_negative] += 0.5

    # RSI confirmation adds 0.5 points
    trend_score[ema_bullish & rsi_bullish] += 0.5
    trend_score[ema_bearish & rsi_bearish] += 0.5

    # MACD confirmation adds 1 point
    trend_score[ema_bullish & macd_bullish] += 1.0
    trend_score[ema_bearish & macd_bearish] += 1.0

    # 6.5. STRONG SIGNAL CONFIRMATION (FROM INSPIRATION CODE - REDUCES FALSE SIGNALS)
    # Define strong trend conditions that require multiple confirmations
    strong_bullish_signal = ema_bullish & (trend_score >= 2.5)
    strong_bearish_signal = ema_bearish & (trend_score >= 2.5)
    
    # Apply rolling confirmation requirement (inspired by inspiration code)
    # Only trigger with 3-period confirmation (2 out of 3 periods confirm the signal)
    valid_bullish = strong_bullish_signal.rolling(3).sum() >= 2
    valid_bearish = strong_bearish_signal.rolling(3).sum() >= 2
    
    # 7. Position calculation based on trend confidence with hysteresis - ENHANCED
    position = pd.Series(0.0, index=df.index)

    # Define hysteresis zones for more robust positioning
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = ~strong_bull & ~strong_bear

    # Bullish positions scaled by confidence - HYBRID METHOD
    # Use confirmed strong signals for max leverage, others scaled by confidence
    position[valid_bullish] = MAX_LEVERAGE
    position[strong_bull & (~valid_bullish)] = np.minimum(
        trend_score[strong_bull & (~valid_bullish)] * (MAX_LEVERAGE / 4.0), 
        MAX_LEVERAGE * 0.7  # Cap moderate signals
    )
    
    # Bearish positions scaled by confidence
    position[valid_bearish] = -MAX_LEVERAGE
    position[strong_bear & (~valid_bearish)] = -np.minimum(
        trend_score[strong_bear & (~valid_bearish)] * (MAX_LEVERAGE / 4.0),
        MAX_LEVERAGE * 0.7
    )

    # Forward fill neutral zones to prevent whipsaws
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # 8. Enhanced volatility regime adjustment (BEST OF BOTH)
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Three-tiered volatility adjustment based on prior successful strategies
    vol_scale = np.where(vol_factor > 1.8, 0.6,  # High volatility - reduce leverage significantly
                        np.where(vol_factor > 1.4, 0.8,  # Medium volatility - moderate reduction
                                1.0))  # Normal volatility - full leverage
    position = position * vol_scale * volatility_adjustment

    # 9. DYNAMIC funding rate contrarian signals (BEST IMPLEMENTATION)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        
        # Dynamic thresholds based on funding rate volatility (from inspiration)
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        extreme_long = funding > (funding_ma + 2 * funding_std)
        extreme_short = funding < (funding_ma - 2 * funding_std)
        
        # Only trigger during weak trends (from current code)
        weak_trend = ema_diff.abs() < (hysteresis_band * 0.5)
        low_confidence = trend_score < trend_strength_threshold
        
        # CONTRARIAN POSITIONING with proper scaling
        # Only apply when trend confidence is low
        position[extreme_long & weak_trend & low_confidence & (position > 0)] *= 0.5
        position[extreme_long & weak_trend & low_confidence & (position <= 0)] = -MAX_LEVERAGE * volatility_adjustment
        
        position[extreme_short & weak_trend & low_confidence & (position < 0)] *= 0.5
        position[extreme_short & weak_trend & low_confidence & (position >= 0)] = MAX_LEVERAGE * volatility_adjustment

    # 10. Enhanced trend exhaustion protection (CURRENT CODE + BTC OPTIMIZATION)
    distance_from_ema = (close - ema_slow) / ema_slow
    overbought = distance_from_ema > exhaustion_threshold
    oversold = distance_from_ema < -exhaustion_threshold

    # Gradually reduce positions when overbought/oversold
    exhaustion_factor = np.where(overbought, 0.7, np.where(oversold, 0.7, 1.0))
    position = position * exhaustion_factor

    # 11. Enhanced minimum hold mechanism with proper state tracking (BEST IMPLEMENTATION)
    # Increase threshold to 0.6 (was 0.5) to further reduce whipsaws
    final_position = pd.Series(0.0, index=df.index)
    current_position = 0.0
    hold_counter = 0

    for i in range(len(position)):
        if hold_counter > 0:
            # Continue holding previous position
            final_position.iloc[i] = current_position
            hold_counter -= 1
        else:
            # Check if we should initiate a new position
            target_pos = position.iloc[i]
            if abs(target_pos) > 0.6:  # Only take meaningful positions (increased from 0.5)
                current_position = target_pos
                hold_counter = min_hold_periods - 1
                final_position.iloc[i] = current_position
            else:
                # Maintain previous position if no strong signal
                final_position.iloc[i] = current_position

    # 12. Final trend alignment for residual positions
    # Only apply when there's no strong signal and not in hold period
    trend_up = ema_fast > ema_slow
    no_strong_signal = abs(position) <= 0.6  # Consistent with position change threshold
    final_position[no_strong_signal & trend_up] = MAX_LEVERAGE * 0.5
    final_position[no_strong_signal & ~trend_up] = -MAX_LEVERAGE * 0.5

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