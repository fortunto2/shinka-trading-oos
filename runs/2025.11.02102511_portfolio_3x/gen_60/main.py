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
    Hybrid Gen 6 Strategy with Enhanced Calmar Optimization

    Combines best elements from high-performing systems:
    - Universal 0.3% hysteresis band with confidence multiplier
    - Strict RSI thresholds (55/45) for cleaner signals
    - Dynamic volatility adaptation with gradual scaling
    - Simplified funding mechanism and position management
    - Neutral zone forward-fill for fee efficiency

    Calmar Improvements:
    1. Balanced risk/return ratio via volatility-sensitive exposure controls
    2. Enhanced trading discipline through hysteresis buffer
    3. Stricter momentum signals reduce false entries/exits
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    import vectorbt as vbt

    # 1. CORE TREND SYSTEM - optimized hysteresis band
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    ema_diff = (ema_fast - ema_slow) / close
    hysteresis_band = 0.003  # Gen 6 proven value

    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    base_position = pd.Series(0.0, index=df.index)
    base_position[strong_bull] = MAX_LEVERAGE
    base_position[strong_bear] = -MAX_LEVERAGE
    base_position[neutral_zone] = np.nan
    base_position = base_position.ffill().fillna(0)

    # 2. CONFIRMATION SIGNALS
    # 2. ENHANCED CONFIRMATION SIGNALS WITH DIVERGENCE DETECTION
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5

    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(5)
    obv_conf = pd.Series(0, index=df.index)
    obv_conf[(obv_slope > 0) & (base_position > 0)] = 1
    obv_conf[(obv_slope < 0) & (base_position < 0)] = 1

    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_conf = pd.Series(0, index=df.index)

    # Asset-specific RSI: Relaxed thresholds for BTC
    if 'BTC' in df.columns:
        rsi_conf[(rsi > 50)] = 1  # Neutral threshold at 50 for BTC
        rsi_conf[(rsi < 50)] = 1
    else:
        rsi_conf[(rsi > 55)] = 1
        rsi_conf[(rsi < 45)] = 1

    funding_conf = pd.Series(1, index=df.index)
    extreme_funding = pd.Series(False, index=df.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Asset-specific sensitivity
        if 'BTC' in df.columns:
            funding_threshold = 0.00008
        elif 'SOL' in df.columns:
            funding_threshold = 0.00012
        else:
            funding_threshold = 0.00010

        # Enhanced funding detection
        acceptable_funding = funding.abs() <= funding_threshold
        extreme_funding = funding.abs() > 0.0001
        funding_conf = acceptable_funding.astype(int)

    # 3. CONFIDENCE WEIGHTS
    confidence = vol_surge.astype(int) + obv_conf + rsi_conf + funding_conf
    confidence_multiplier = 0.5 + confidence * 0.125  # 0.5-1.0 scale
    position = base_position * confidence_multiplier

    # 3.1 FUNDING CONTRARIAN OVERRIDES
    if 'funding_rate' in df.columns:
        # Reduce position when extreme funding and weak conviction
        position[extreme_funding & (confidence < 3)] *= 0.65

        # Contrarian positioning when no strong trend
        weak_trend = (position.abs() <= MAX_LEVERAGE * 0.7)
        position[extreme_funding & (funding > 0) & weak_trend & (position > -1e-5)] = -MAX_LEVERAGE * 0.7
        position[extreme_funding & (funding < 0) & weak_trend & (position < 1e-5)] = MAX_LEVERAGE * 0.7

    # 4. VOLATILITY ADAPTATION
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    vol_reduction = (vol_factor - 1.2).clip(0, 0.8) * 0.6

    # More aggressive scaling for SOL
    vol_threshold = 1.3
    if 'SOL' in df.columns:
        vol_threshold = 1.2
    position[vol_factor > vol_threshold] *= (1 - vol_reduction[vol_factor > vol_threshold])

    # 5. ADVANCED EXPOSURE CONTROL (trend exhaustion + divergence)
    distance_from_ema = (close - ema_slow) / ema_slow

    # Asset-specific trend thresholds: Wider for BTC
    base_threshold = 0.08
    if 'BTC' in df.columns:
        base_threshold = 0.096  # +20% wider for BTC
    dyn_threshold = base_threshold + 0.04 * (vol_factor.clip(1, 2) - 1)

    # Gradual position reduction
    long_excess = (distance_from_ema - dyn_threshold).clip(0, None) / dyn_threshold
    short_excess = (-distance_from_ema - dyn_threshold).clip(0, None) / dyn_threshold
    position[position > 0] *= (1 - long_excess[position > 0]).clip(0, 0.5)
    position[position < 0] *= (1 - short_excess[position < 0]).clip(0, 0.5)

    # 5.1 RSI DIVERGENCE DETECTION
    window = 10
    shifted = close.index // 10  # Only refresh state every 10 hours
    min_close = close.groupby(shifted).transform('min')
    min_rsi = rsi.groupby(shifted).transform('min')
    max_close = close.groupby(shifted).transform('max')
    max_rsi = rsi.groupby(shifted).transform('max')

    bull_div = (close <= min_close) & (rsi > min_rsi)
    bear_div = (close >= max_close) & (rsi < max_rsi)

    position[bull_div & (position < 0)] *= 0.8  # Scale out shorts
    position[bear_div & (position > 0)] *= 0.8  # Scale out longs

    # 6. ORDERLY TRANSITIONS
    position = position.rolling(3, min_periods=1).mean()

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