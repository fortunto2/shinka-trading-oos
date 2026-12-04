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
    Improved Adaptive Hybrid Strategy - Multi-Asset Always-In Portfolio

    Key Improvements:
    1. SIMPLIFIED CORE LOGIC: Clean EMA crossover with proven hysteresis
    2. EFFECTIVE CONFIDENCE SCORING: 0-4 point system with proper weighting
    3. ENHANCED RISK MANAGEMENT: Convex volatility scaling + trend exhaustion
    4. ASSET-SPECIFIC TUNING: Parameters optimized per asset class
    5. FIXED FUNDING LOGIC: Proper contrarian implementation

    Performance Focus:
    - Higher Calmar through better drawdown control
    - Improved BTC/SOL performance via specialized parameters
    - Reduced trading frequency while maintaining responsiveness
    - Enhanced risk-adjusted returns through intelligent scaling
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # Determine asset type for parameter customization
    asset_name = 'ETH'  # Default
    if 'BTC' in df.columns:
        asset_name = 'BTC'
    elif 'SOL' in df.columns:
        asset_name = 'SOL'

    # Asset-specific parameters (optimized from top performers)
    asset_params = {
        'BTC': {
            'rsi_bull_threshold': 55,
            'rsi_bear_threshold': 45,
            'vol_scaling_factor': 0.9,
            'funding_threshold': 0.00008,
            'exhaustion_threshold_long': 0.08,
            'exhaustion_threshold_short': 0.08
        },
        'ETH': {
            'rsi_bull_threshold': 52,
            'rsi_bear_threshold': 48,
            'vol_scaling_factor': 1.0,
            'funding_threshold': 0.00010,
            'exhaustion_threshold_long': 0.07,
            'exhaustion_threshold_short': 0.09
        },
        'SOL': {
            'rsi_bull_threshold': 53,
            'rsi_bear_threshold': 47,
            'vol_scaling_factor': 1.2,
            'funding_threshold': 0.00012,
            'exhaustion_threshold_long': 0.09,
            'exhaustion_threshold_short': 0.11
        }
    }.get(asset_name, {
        'rsi_bull_threshold': 52,
        'rsi_bear_threshold': 48,
        'vol_scaling_factor': 1.0,
        'funding_threshold': 0.00010,
        'exhaustion_threshold_long': 0.07,
        'exhaustion_threshold_short': 0.09
    })

    # ===== 1. CORE TREND SYSTEM =====
    # EMA crossover with proven hysteresis band
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    ema_diff = (ema_fast - ema_slow) / close
    hysteresis_band = 0.003  # Gen 6 proven value

    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # Base position with forward fill (critical for fee efficiency)
    base_position = pd.Series(0.0, index=df.index)
    base_position[strong_bull] = MAX_LEVERAGE
    base_position[strong_bear] = -MAX_LEVERAGE
    base_position[neutral_zone] = np.nan
    base_position = base_position.ffill().fillna(0)

    # ===== 2. CONFIRMATION SIGNALS =====
    # Volume surge detection
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5

    # OBV momentum confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(5)
    obv_bull = obv_slope > 0
    obv_bear = obv_slope < 0

    # RSI momentum confirmation
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bull = rsi > asset_params['rsi_bull_threshold']
    rsi_bear = rsi < asset_params['rsi_bear_threshold']

    # Funding rate contrarian signal
    funding_conf = pd.Series(1, index=df.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_threshold = asset_params['funding_threshold']

        # Contrarian approach: fade extreme funding rates
        extreme_long_funding = funding > funding_threshold
        extreme_short_funding = funding < -funding_threshold

        # Reduce long exposure when funding is extremely positive
        # Reduce short exposure when funding is extremely negative
        funding_conf = pd.Series(1, index=df.index)
        funding_conf[extreme_long_funding & (base_position > 0)] = 0.5
        funding_conf[extreme_short_funding & (base_position < 0)] = 0.5

    # ===== 3. CONFIDENCE SCORING =====
    # Calculate confidence points (0-4)
    confidence_points = pd.Series(0, index=df.index)

    # Volume confirmation (1 point)
    confidence_points[(vol_surge & ((base_position > 0) | (base_position < 0)))] += 1

    # OBV confirmation (1 point)
    confidence_points[((obv_bull & (base_position > 0)) | (obv_bear & (base_position < 0)))] += 1

    # RSI confirmation (1 point)
    confidence_points[((rsi_bull & (base_position > 0)) | (rsi_bear & (base_position < 0)))] += 1

    # Base trend signal (1 point - always counts when not neutral)
    confidence_points[base_position != 0] += 1

    # Confidence multiplier: maps 0-4 points to 0.3-1.0 leverage multiplier
    # This allows for more aggressive scaling when confidence is high
    confidence_multiplier = 0.3 + (confidence_points / 4.0) * 0.7

    # Apply confidence to base position
    position = base_position * confidence_multiplier

    # Apply funding rate adjustments
    position = position * funding_conf

    # ===== 4. VOLATILITY SCALING =====
    # Convex volatility scaling with sharper response in extremes
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Smooth convex scaling function
    vol_reduction = np.tanh(np.maximum(0, vol_factor - 1.0) * 1.5) * 0.7
    vol_scaling = 1 - vol_reduction * asset_params['vol_scaling_factor']
    position = position * vol_scaling

    # ===== 5. TREND EXHAUSTION PROTECTION =====
    # Dynamic trend exhaustion based on distance from EMA
    distance_from_ema = (close - ema_slow) / ema_slow

    # Asymmetric thresholds for long/short
    long_threshold = asset_params['exhaustion_threshold_long']
    short_threshold = asset_params['exhaustion_threshold_short']

    # Gradual exhaustion scaling
    long_exhaustion = np.maximum(0, distance_from_ema - long_threshold) / long_threshold
    short_exhaustion = np.maximum(0, -distance_from_ema - short_threshold) / short_threshold

    # Apply exhaustion scaling (reduce but don't eliminate)
    exhaustion_scaling = 1 - 0.4 * np.minimum(1, np.maximum(long_exhaustion, short_exhaustion))
    position = position * exhaustion_scaling

    # ===== 6. POSITION SMOOTHING =====
    # Light smoothing to reduce unnecessary trades
    position = position.rolling(3, min_periods=1).mean()

    # Final safety check to ensure position limits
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