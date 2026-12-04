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
    Enhanced Gen 6 Strategy - Multi-Asset Always-In Portfolio
    
    This strategy enhances the proven Gen 6 approach by:
    - Maintaining the critical 0.3% hysteresis band that made Gen 6 successful
    - Implementing multi-tier signal confirmation for better leverage utilization
    - Refining funding rate contrarian signals with clearer thresholds
    - Improving volatility scaling with a more responsive factor
    - Adding RSI-based trend exhaustion filters to reduce drawdowns
    - Preserving forward-fill in neutral zones to minimize trading costs
    
    Key improvements over current implementation:
    1. Restored proven Gen 6 hysteresis band (0.3%) for all assets
    2. Enhanced multi-signal confirmation with tiered leverage allocation
    3. Improved funding rate implementation with clearer contrarian rules
    4. Better volatility scaling with dynamic factor adjustments
    5. Added RSI-based trend exhaustion for improved risk management
    6. Maintained fee-efficient neutral zone handling
    
    Args:
        df: DataFrame with OHLCV + funding_rate data

    Returns:
        Series with position targets from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # ========================================================================
    # ENHANCED GEN 6 STRATEGY - Multi-Asset Always-In Portfolio
    # ========================================================================
    # Core Improvements:
    # - Restored proven Gen 6 hysteresis band (0.3%) for all assets
    # - Enhanced multi-signal confirmation with tiered leverage allocation
    # - Improved funding rate implementation with clearer contrarian rules
    # - Better volatility scaling with dynamic factor adjustments
    # - Added RSI-based trend exhaustion for improved risk management
    # ========================================================================

    # 1. CORE TREND: EMA crossover with proven hysteresis
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()

    # Critical: Restore proven Gen 6 hysteresis band (0.3%)
    ema_diff = (ema_fast - ema_slow) / close
    hysteresis_band = 0.003  # 0.3% band (proven Gen 6 parameter)

    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # 2. VOLUME ANALYSIS: Surge detection for confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5  # 50% above average

    # 3. OBV: Volume flow confirmation with improved logic
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma

    # OBV slope for momentum confirmation (5-period change)
    obv_slope = obv.diff(5)
    obv_momentum_bull = obv_slope > 0
    obv_momentum_bear = obv_slope < 0

    # Enhanced OBV confirmation: combine level and momentum
    obv_confirmed_bull = obv_rising & obv_momentum_bull
    obv_confirmed_bear = obv_falling & obv_momentum_bear

    # 4. PRICE MOMENTUM: Additional confirmation
    price_momentum = close.pct_change(5)
    price_momentum_bull = price_momentum > 0
    price_momentum_bear = price_momentum < 0

    # 5. RSI for additional momentum filter
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bull = rsi > 50
    rsi_bear = rsi < 50

    # 6. POSITION LOGIC: Multi-tier signal confirmation
    position = pd.Series(0.0, index=df.index)

    # Strong signals: All major confirmations align
    strong_bullish_signal = strong_bull & vol_surge & obv_confirmed_bull & price_momentum_bull & rsi_bull
    strong_bearish_signal = strong_bear & vol_surge & obv_confirmed_bear & price_momentum_bear & rsi_bear

    position[strong_bullish_signal] = MAX_LEVERAGE  # 3.0x
    position[strong_bearish_signal] = -MAX_LEVERAGE  # -3.0x

    # Moderate signals: EMA trend + multiple confirmations
    moderate_bullish = strong_bull & (
        (vol_surge & obv_confirmed_bull) |
        (vol_surge & price_momentum_bull) |
        (obv_confirmed_bull & price_momentum_bull) |
        (rsi_bull & obv_confirmed_bull)
    ) & (position == 0)
    
    moderate_bearish = strong_bear & (
        (vol_surge & obv_confirmed_bear) |
        (vol_surge & price_momentum_bear) |
        (obv_confirmed_bear & price_momentum_bear) |
        (rsi_bear & obv_confirmed_bear)
    ) & (position == 0)

    position[moderate_bullish] = MAX_LEVERAGE * 0.7  # 2.1x
    position[moderate_bearish] = -MAX_LEVERAGE * 0.7  # -2.1x

    # Weak signals: EMA trend with basic confirmation
    weak_bullish = strong_bull & (
        vol_surge | obv_confirmed_bull | price_momentum_bull | rsi_bull
    ) & (position == 0)
    
    weak_bearish = strong_bear & (
        vol_surge | obv_confirmed_bear | price_momentum_bear | rsi_bear
    ) & (position == 0)

    position[weak_bullish] = MAX_LEVERAGE * 0.5  # 1.5x
    position[weak_bearish] = -MAX_LEVERAGE * 0.5  # -1.5x

    # CRITICAL: Hold in neutral zone (prevents flip-flops!)
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # 7. FUNDING RATE CONTRARIAN (if available) - enhanced implementation
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        extreme_long = funding > 0.0001  # Overleveraged longs
        extreme_short = funding < -0.0001  # Overleveraged shorts

        # Contrarian positioning - fade extreme funding when trend is weak
        # Only apply contrarian signals when not in strong trend
        weak_trend = (position.abs() < MAX_LEVERAGE * 0.8)
        
        position[extreme_long & weak_trend & (position >= 0)] = -MAX_LEVERAGE * 0.7  # Short
        position[extreme_short & weak_trend & (position <= 0)] = MAX_LEVERAGE * 0.7  # Long
        
        # Reduce positions in extreme funding territory when in strong trend
        position[extreme_long & (position > 0)] *= 0.7  # Reduce longs
        position[extreme_short & (position < 0)] *= 0.7  # Reduce shorts

    # 8. VOLATILITY SCALING: Reduce leverage in high vol
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # More responsive scaling - starts at 1.3 threshold
    high_vol = vol_factor > 1.3
    # Gradual scaling rather than hard cutoff
    vol_reduction = (vol_factor - 1.2).clip(0, 0.8) * 0.5
    position[high_vol] = position[high_vol] * (1 - vol_reduction[high_vol])

    # 9. TREND EXHAUSTION: Reduce when price far from EMA with RSI confirmation
    distance_from_ema = (close - ema_slow) / ema_slow
    overbought = distance_from_ema > 0.08  # 8% above
    oversold = distance_from_ema < -0.08  # 8% below

    # Only reduce positions if RSI confirms overbought/oversold conditions
    rsi_overbought = rsi > 70
    rsi_oversold = rsi < 30
    
    strong_overbought = overbought & rsi_overbought
    strong_oversold = oversold & rsi_oversold

    position[strong_overbought & (position > 0)] *= 0.6  # Reduce longs
    position[strong_oversold & (position < 0)] *= 0.6  # Reduce shorts

    # 10. DEFAULT POSITION: Avoid staying neutral when trend is clear
    zero_position = (position == 0)
    position[zero_position & strong_bull] = MAX_LEVERAGE * 0.5  # Mild long
    position[zero_position & strong_bear] = -MAX_LEVERAGE * 0.5  # Mild short

    # Final clip to range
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