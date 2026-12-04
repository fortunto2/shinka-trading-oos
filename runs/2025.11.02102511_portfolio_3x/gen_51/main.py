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
    Optimized Gen 6 Strategy with Asset-Specific Enhancements - Multi-Asset Always-In Portfolio

    This strategy builds upon the proven Gen 6 approach with critical improvements:
    - Maintains the essential 0.3% hysteresis band for fee efficiency
    - Implements asset-specific parameters to fix BTC performance issues
    - Uses confidence scoring system for smoother position transitions
    - Enhances funding rate contrarian signals with clearer thresholds
    - Improves volatility scaling with more aggressive factor adjustments
    - Adds RSI-based trend exhaustion with divergence detection
    - Preserves forward-fill in neutral zones to minimize trading costs

    Key improvements over current implementation:
    1. Asset-specific hysteresis and RSI thresholds (BTC needs special treatment)
    2. Confidence scoring system (0-4 points) for smooth leverage allocation
    3. Enhanced OBV momentum confirmation with 5-period slope analysis
    4. Improved funding rate implementation with asset-specific sensitivity
    5. Better volatility scaling with dynamic factor adjustments
    6. RSI divergence detection for early trend exhaustion signals
    7. Smoother position transitions to reduce whipsaws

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
    # OPTIMIZED GEN 6 STRATEGY - Multi-Asset Always-In Portfolio
    # ========================================================================
    # Core Improvements:
    # - Asset-specific parameters to address individual asset weaknesses
    # - Confidence scoring system for smooth position transitions
    # - Enhanced multi-signal confirmation with better weighting
    # - Improved funding rate implementation with clearer contrarian rules
    # - Better volatility scaling with dynamic factor adjustments
    # - RSI divergence detection for improved risk management
    # ========================================================================

    # 1. CORE TREND: EMA crossover with asset-specific hysteresis
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()

    # Asset-specific hysteresis bands to address individual asset characteristics
    ema_diff = (ema_fast - ema_slow) / close

    # Wider band for BTC (more conservative), standard for ETH, adaptive for SOL
    if 'BTC' in df.columns:
        hysteresis_band = 0.004  # 0.4% band for BTC (more conservative)
    elif 'SOL' in df.columns:
        # Adaptive band for SOL based on volatility
        atr = vbt.ATR.run(high, low, close, window=14).atr
        atr_pct = atr / close
        vol_factor = atr_pct / atr_pct.rolling(50).mean()
        hysteresis_band = 0.003 + 0.001 * (vol_factor - 1.0).clip(0, 1)
    else:
        hysteresis_band = 0.003  # 0.3% band for ETH (standard Gen 6)

    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # Base position from EMA trend (with neutral zone handling)
    base_position = pd.Series(0.0, index=df.index)
    base_position[strong_bull] = MAX_LEVERAGE
    base_position[strong_bear] = -MAX_LEVERAGE
    base_position[neutral_zone] = np.nan
    base_position = base_position.fillna(method='ffill').fillna(0)

    # 2. VOLUME ANALYSIS: Surge detection with standard 1.5x threshold
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5  # 50% above average

    # 3. OBV ANALYSIS WITH MOMENTUM CONFIRMATION
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_slope = obv.diff(5)
    obv_momentum_bull = (obv_slope > 0)
    obv_momentum_bear = (obv_slope < 0)

    # OBV confirmation: Must align with trending direction
    obv_confirm = pd.Series(0, index=df.index)
    obv_confirm[(base_position > 0) & obv_momentum_bull] = 1
    obv_confirm[(base_position < 0) & obv_momentum_bear] = 1

    # 4. RSI MOMENTUM with asset-specific thresholds
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_confirm = pd.Series(0, index=df.index)

    # Asset-specific RSI thresholds (BTC needs stronger confirmation)
    if 'BTC' in df.columns:
        rsi_confirm[(base_position > 0) & (rsi > 55)] = 1  # Stronger bullish confirmation for BTC
        rsi_confirm[(base_position < 0) & (rsi < 45)] = 1  # Stronger bearish confirmation for BTC
    else:
        rsi_confirm[(base_position > 0) & (rsi > 50)] = 1
        rsi_confirm[(base_position < 0) & (rsi < 50)] = 1

    # 5. FUNDING RATE CONFIRMATION (with asset-specific sensitivity)
    funding_confirm = pd.Series(0, index=df.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']

        # Asset-specific funding sensitivity
        if 'BTC' in df.columns:
            funding_threshold = 0.00008  # More sensitive for BTC
        elif 'SOL' in df.columns:
            funding_threshold = 0.00012  # Less sensitive for SOL
        else:
            funding_threshold = 0.00010  # ETH default

        # Funding is acceptable when NOT extreme
        funding_acceptable = funding.abs() <= funding_threshold
        funding_confirm = funding_acceptable.astype(int)
    else:
        funding_confirm = pd.Series(1, index=df.index)  # Default if no funding data

    # 6. CONFIDENCE SCORING (0-4 points)
    confidence_points = vol_surge.astype(int) + obv_confirm + rsi_confirm + funding_confirm
    # Confidence multiplier: 0.5 (min) to 1.0 (max) in 0.125 increments
    confidence_multiplier = 0.5 + confidence_points * 0.125

    # Apply confidence to base position for smooth transitions
    position = base_position * confidence_multiplier

    # 7. FUNDING RATE CONTRARIAN (if available) - refined implementation
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        extreme_long = funding > 0.0001  # Overleveraged longs
        extreme_short = funding < -0.0001  # Overleveraged shorts

        # Asset-specific sensitivity
        reduction_factor = 0.7 if 'BTC' in df.columns or 'SOL' in df.columns else 0.5
        contrarian_strength = 0.6 if 'BTC' in df.columns or 'SOL' in df.columns else 0.8

        # Only apply strong contrarian when trend is weak (low confidence)
        weak_trend = confidence_points < 2
        position[extreme_long & (position > 0) & weak_trend] *= reduction_factor
        position[extreme_long & (position <= 0) & weak_trend] = -MAX_LEVERAGE * contrarian_strength

        position[extreme_short & (position < 0) & weak_trend] *= reduction_factor
        position[extreme_short & (position >= 0) & weak_trend] = MAX_LEVERAGE * contrarian_strength

    # 8. VOLATILITY SCALING: Reduce leverage in high vol with adaptive lookback
    # Adaptive ATR lookback based on volatility regime
    vol_regime = close.pct_change().rolling(20).std() / close.pct_change().rolling(100).std()
    adaptive_atr_window = (14 + (vol_regime - 1) * 5).clip(8, 25).round().astype(int)

    # Calculate ATR with adaptive window
    atr_values = pd.Series(np.nan, index=close.index)
    for window in adaptive_atr_window.unique():
        mask = adaptive_atr_window == window
        if mask.any():
            atr_temp = vbt.ATR.run(high[mask], low[mask], close[mask], window=window).atr
            atr_values[mask] = atr_temp

    atr = atr_values
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # More aggressive scaling - starts at 1.3 threshold
    high_vol = vol_factor > 1.3
    # Gradual scaling rather than hard cutoff
    vol_reduction = (vol_factor - 1.2).clip(0, 0.8) * 0.6
    position[high_vol] = position[high_vol] * (1 - vol_reduction[high_vol])

    # 9. TREND EXHAUSTION: Reduce when price far from EMA with RSI confirmation
    distance_from_ema = (close - ema_slow) / ema_slow
    # Dynamic threshold based on volatility
    base_threshold = 0.08
    dynamic_threshold = base_threshold + 0.04 * vol_factor.clip(1, 2) - 0.04

    overbought = distance_from_ema > dynamic_threshold
    oversold = distance_from_ema < -dynamic_threshold

    # RSI overbought/oversold confirmation
    rsi_overbought = rsi > 70
    rsi_oversold = rsi < 30

    # Improved RSI divergence detection with volume confirmation
    window = 10
    min_close = close.rolling(window).min()
    min_rsi = rsi.rolling(window).min()
    max_close = close.rolling(window).max()
    max_rsi = rsi.rolling(window).max()

    bullish_divergence = (close == min_close) & (rsi > min_rsi) & (rsi < 50) & (volume > vol_ma)
    bearish_divergence = (close == max_close) & (rsi < max_rsi) & (rsi > 50) & (volume > vol_ma)

    # Strong exhaustion signals
    strong_overbought = overbought & rsi_overbought
    strong_oversold = oversold & rsi_oversold

    position[strong_overbought & (position > 0)] *= 0.6  # Reduce longs
    position[strong_oversold & (position < 0)] *= 0.6  # Reduce shorts

    # Divergence signals (reduce positions even before extreme levels)
    position[bullish_divergence & (position > 0)] *= 0.8
    position[bearish_divergence & (position < 0)] *= 0.8

    # 10. SMOOTHING TRANSITIONS (median filter for stability)
    position = position.rolling(5, min_periods=1).median()

    # Final safety cap to ensure position limits are not exceeded
    return position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)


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