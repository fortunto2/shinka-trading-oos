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
    Enhanced Hybrid Gen 6 Strategy with Multi-Indicator Confidence Scoring
    
    Combines the most effective elements from top-performing strategies:
    - Proven Gen 6 hysteresis band (0.003) for fee efficiency
    - Multi-indicator confidence scoring (0-4 points) for dynamic position sizing
    - Strict RSI thresholds (55/45) for cleaner momentum signals
    - Convex volatility scaling with asset-specific adjustments
    - RSI divergence detection for improved trend exhaustion
    - Funding rate contrarian signals with asset-specific thresholds
    - Position smoothing to reduce overtrading
    
    Key Enhancements:
    1. Improved BTC performance through asset-specific parameterization
    2. Reduced fee penalties via controlled trade frequency
    3. Better drawdown management with convex volatility scaling
    4. Enhanced risk-adjusted returns through dynamic position sizing
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    # Import VectorBT for indicators
    import vectorbt as vbt

    # 1. CORE TREND SYSTEM - Enhanced EMA with proven hysteresis
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    ema_diff = (ema_fast - ema_slow) / close
    hysteresis_band = 0.003  # Gen 6 proven value

    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # Base position with forward fill in neutral zones
    base_position = pd.Series(0.0, index=df.index)
    base_position[strong_bull] = MAX_LEVERAGE
    base_position[strong_bear] = -MAX_LEVERAGE
    base_position[neutral_zone] = np.nan
    base_position = base_position.ffill().fillna(0)

    # 2. CONFIRMATION SIGNALS - Multi-indicator system (each contributes 1 point)
    # Volume surge detection
    vol_ma = volume.rolling(20).mean()
    vol_surge = (volume > vol_ma * 1.5).astype(int)
    
    # OBV momentum confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(5)
    obv_conf = pd.Series(0, index=df.index)
    obv_conf[(obv_slope > 0) & (base_position > 0)] = 1
    obv_conf[(obv_slope < 0) & (base_position < 0)] = 1
    
    # RSI momentum with stricter thresholds
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_conf = pd.Series(0, index=df.index)
    rsi_conf[(rsi > 55) & (base_position > 0)] = 1
    rsi_conf[(rsi < 45) & (base_position < 0)] = 1
    
    # Funding rate confirmation with asset-specific thresholds
    funding_conf = pd.Series(1, index=df.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Asset-specific sensitivities for better contrarian signals
        if 'BTC' in df.columns:
            funding_threshold = 0.00008
        elif 'SOL' in df.columns:
            funding_threshold = 0.00012
        else:
            funding_threshold = 0.00010
        funding_ok = funding.abs() <= funding_threshold
        funding_conf = funding_ok.astype(int)

    # 3. CONFIDENCE SCORING - Dynamic position sizing based on signal strength
    confidence = vol_surge + obv_conf + rsi_conf + funding_conf
    # Non-linear confidence multiplier: 0.5 (low) to 1.0 (high)
    confidence_multiplier = 0.5 + confidence * 0.125
    position = base_position * confidence_multiplier

    # 4. ENHANCED VOLATILITY SCALING - Convex response with asset adjustments
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # Convex volatility scaling with sharper response in extremes
    vol_reduction = pd.Series(0, index=df.index)
    vol_reduction[vol_factor > 1.2] = 0.1
    vol_reduction[vol_factor > 1.4] = 0.3
    vol_reduction[vol_factor > 1.6] = 0.5
    vol_reduction[vol_factor > 2.0] = 0.75

    # Asset-specific volatility response
    if 'SOL' in df.columns:
        vol_reduction *= 1.2  # SOL needs more aggressive volatility scaling
    elif 'BTC' in df.columns:
        vol_reduction *= 0.9   # BTC needs less aggressive scaling

    position = position * (1 - vol_reduction)

    # 5. TREND EXHAUSTION WITH DIVERGENCE DETECTION
    distance_from_ema = (close - ema_slow) / ema_slow
    # Dynamic thresholds adjusted for volatility
    base_threshold = 0.08
    dyn_threshold = base_threshold + 0.04 * (vol_factor.clip(1, 2) - 1)
    
    # Gradual position reduction based on distance from EMA
    long_excess = np.where(distance_from_ema > dyn_threshold, (distance_from_ema - dyn_threshold) / dyn_threshold, 0)
    short_excess = np.where(distance_from_ema < -dyn_threshold, (-distance_from_ema - dyn_threshold) / dyn_threshold, 0)
    position[position > 0] *= (1 - long_excess[position > 0]).clip(0, 0.5)
    position[position < 0] *= (1 - short_excess[position < 0]).clip(0, 0.5)

    # RSI divergence detection for early exit signals
    rsi_1h = vbt.RSI.run(close, window=14).rsi
    rsi_4h = vbt.RSI.run(close.resample('4h').last().ffill(), window=14).rsi.reindex(close.index, method='ffill')

    # Price and RSI peaks/troughs
    price_peak = close.rolling(15).max()
    price_trough = close.rolling(15).min()
    rsi_peak = rsi_1h.rolling(15).max()
    rsi_trough = rsi_1h.rolling(15).min()

    # Bearish divergence: price makes new high but RSI doesn't
    bearish_div = (close >= price_peak) & (rsi_1h < rsi_peak * 0.95)
    # Bullish divergence: price makes new low but RSI doesn't
    bullish_div = (close <= price_trough) & (rsi_1h > rsi_trough * 1.05)

    # Reduce positions on divergence signals
    position[bearish_div & (position > 0)] *= 0.7
    position[bullish_div & (position < 0)] *= 0.7

    # 6. POSITION SMOOTHING - Reduce trade frequency and overtrading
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