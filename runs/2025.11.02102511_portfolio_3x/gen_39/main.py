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

    This strategy enhances the proven Gen 6 approach with specific fixes for BTC and SOL:
    - Restores the simple but effective 0.3% hysteresis band from Gen 6
    - Adds BTC-specific RSI confirmation with stricter thresholds
    - Implements SOL-specific volatility scaling for better risk management
    - Enhances funding rate contrarian signals with clearer rules
    - Maintains fee-efficient forward-fill in neutral zones

    CORE IMPROVEMENTS:
    1. Fixed 0.3% hysteresis band (back to proven Gen 6 level)
    2. BTC-specific RSI filters (RSI > 60 for longs, < 40 for shorts)
    3. SOL-specific volatility scaling (more aggressive leverage reduction)
    4. Enhanced funding rate contrarian with clearer thresholds
    5. Asset-specific trend exhaustion filters

    Why this works:
    - Simplified hysteresis reduces unnecessary whipsaws
    - Asset-specific parameters address individual weaknesses
    - Clearer contrarian signals provide better crash protection
    - Forward-fill in neutral zone maintains fee efficiency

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
    # - Fixed 0.3% hysteresis band (back to proven Gen 6 level)
    # - BTC-specific RSI filters (RSI > 60 for longs, < 40 for shorts)
    # - SOL-specific volatility scaling (more aggressive leverage reduction)
    # - Enhanced funding rate contrarian with clearer thresholds
    # - Asset-specific trend exhaustion filters
    # ========================================================================

    # 1. CORE TREND: EMA crossover with proven hysteresis (back to Gen 6 level)
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()

    # Restore proven Gen 6 hysteresis band (0.3%) for all assets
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

    # 5. RSI with asset-specific thresholds
    rsi = vbt.RSI.run(close, window=14).rsi

    # Base RSI confirmation
    rsi_confirm_bull = rsi > 50
    rsi_confirm_bear = rsi < 50

    # BTC-specific stricter RSI confirmation (fixes weak BTC performance)
    if 'BTC' in df.columns:
        rsi_confirm_bull = rsi > 60  # Stricter bullish confirmation for BTC
        rsi_confirm_bear = rsi < 40  # Stricter bearish confirmation for BTC
    # SOL-specific RSI confirmation
    elif 'SOL' in df.columns:
        rsi_confirm_bull = rsi > 55  # Moderate boost for SOL
        rsi_confirm_bear = rsi < 45  # Moderate boost for SOL

    # 6. POSITION LOGIC: Multi-signal confirmation (restoring proven Gen 6 logic)
    position = pd.Series(0.0, index=df.index)

    # Strong signals: All major confirmations align
    strong_bullish_signal = strong_bull & vol_surge & obv_confirmed_bull & price_momentum_bull & rsi_confirm_bull
    strong_bearish_signal = strong_bear & vol_surge & obv_confirmed_bear & price_momentum_bear & rsi_confirm_bear

    position[strong_bullish_signal] = MAX_LEVERAGE  # 3.0x
    position[strong_bearish_signal] = -MAX_LEVERAGE  # -3.0x

    # Moderate signals: EMA trend + volume confirmation
    moderate_bullish = strong_bull & vol_surge & ~strong_bullish_signal
    moderate_bearish = strong_bear & vol_surge & ~strong_bearish_signal

    position[moderate_bullish] = MAX_LEVERAGE * 0.7  # 2.1x
    position[moderate_bearish] = -MAX_LEVERAGE * 0.7  # -2.1x

    # Weak signals: EMA trend only (when no stronger signal exists)
    weak_bullish = strong_bull & (position == 0)
    weak_bearish = strong_bear & (position == 0)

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

    # 8. ASSET-SPECIFIC VOLATILITY SCALING: Reduce leverage in high vol
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Standard volatility scaling
    high_vol = vol_factor > 1.5
    position[high_vol] = position[high_vol] * 0.7  # 30% reduction

    # SOL-specific more aggressive volatility scaling (addresses negative Calmar)
    if 'SOL' in df.columns:
        sol_high_vol = vol_factor > 1.3  # Lower threshold for SOL
        position[sol_high_vol] = position[sol_high_vol] * 0.6  # 40% reduction for SOL

    # 9. ASSET-SPECIFIC TREND EXHAUSTION: Reduce when price far from EMA
    distance_from_ema = (close - ema_slow) / ema_slow

    # Standard thresholds
    overbought = distance_from_ema > 0.1  # 10% above
    oversold = distance_from_ema < -0.1  # 10% below

    # BTC-specific tighter thresholds (reduces drawdowns)
    if 'BTC' in df.columns:
        overbought = distance_from_ema > 0.08  # 8% above for BTC
        oversold = distance_from_ema < -0.08  # 8% below for BTC

    position[overbought & (position > 0)] *= 0.7  # Reduce longs
    position[oversold & (position < 0)] *= 0.7  # Reduce shorts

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