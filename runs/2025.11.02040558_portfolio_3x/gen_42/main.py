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
    Calculate volume and funding rate driven position signal.

    This strategy focuses on:
    1. Volume flow analysis using OBV divergences
    2. Funding rate extremes indicating overleveraged positions
    3. Hysteresis zones to reduce whipsaws and fee drag
    4. Dynamic leverage based on signal strength

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Volume Flow Analysis using OBV
    obv = vbt.OBV.run(close, volume).obv
    obv_ema = obv.ewm(span=20).mean()

    # OBV slope for trend detection with minimum price move requirement
    obv_slope_period = 20
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=10).mean()

    # Price slope for comparison
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=10).mean()

    # Minimum price move requirement (1.5%) for valid divergence
    min_price_move = 0.015
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close

    # Divergence signals
    bullish_div = (obv_slope_smooth > 0) & (price_slope_smooth < 0) & (price_range > min_price_move)
    bearish_div = (obv_slope_smooth < 0) & (price_slope_smooth > 0) & (price_range > min_price_move)

    # Strong volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > (vol_ma * 1.5)
    vol_weak = volume < (vol_ma * 0.7)

    # 2. Funding Rate Analysis
    funding_ma = funding_rate.rolling(24).mean()  # 24-hour average
    funding_std = funding_rate.rolling(24).std()

    # Extreme funding rates indicating overleveraged positions
    funding_extreme_long = funding_rate > (funding_ma + 2 * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - 2 * funding_std)

    # Funding rate trend reversal signal
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma)
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma)

    # 3. Price Momentum Filter
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()

    # Add EMA slope for stronger trend confirmation
    ema_8_slope = ema_8.diff(5)
    ema_21_slope = ema_21.diff(5)

    price_trend_bull = (ema_8 > ema_21) & (ema_21 > ema_50) & (ema_8_slope > 0)
    price_trend_bear = (ema_8 < ema_21) & (ema_21 < ema_50) & (ema_8_slope < 0)

    # Momentum strength
    momentum_strength = abs((ema_8 / ema_50) - 1)

    # 4. Volatility Filter
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_norm = atr / close
    vol_threshold = atr_norm.rolling(50).quantile(0.8)
    high_vol = atr_norm > vol_threshold

    # 5. Composite Signal Generation with Hysteresis
    # Base signal components
    obv_signal = pd.Series(0.0, index=df.index)
    obv_signal[bullish_div] = 1.0
    obv_signal[bearish_div] = -1.0

    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_extreme_long] = -1.5  # Fade overleveraged longs
    funding_signal[funding_extreme_short] = 1.5  # Fade overleveraged shorts
    funding_signal[funding_reversal_bull] = 0.5
    funding_signal[funding_reversal_bear] = -0.5

    price_signal = pd.Series(0.0, index=df.index)
    price_signal[price_trend_bull] = 1.0
    price_signal[price_trend_bear] = -1.0

    # Volume confirmation multiplier
    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.3
    vol_multiplier[vol_weak] = 0.7

    # Combined signal with hysteresis zones
    raw_signal = obv_signal + funding_signal + price_signal

    # Enhanced adaptive hysteresis with volume confirmation
    base_threshold = 0.3
    vol_factor = atr_norm / atr_norm.rolling(50).median()

    # Volume-adjusted threshold: widen bands during low volume, tighten during high volume
    vol_confirmation = volume / volume.rolling(20).mean()
    volume_factor = 1 / vol_confirmation.clip(0.5, 2.0)  # Inverse relationship

    # Combined adaptive threshold
    adaptive_threshold = base_threshold * vol_factor.clip(0.7, 1.3) * volume_factor.clip(0.8, 1.2)

    # Apply hysteresis to reduce whipsaws
    position = pd.Series(0.0, index=df.index)

    # Strong buy zone (requires volume confirmation for high conviction)
    strong_buy = (raw_signal > 1.2) & (vol_confirmation > 1.2)
    # Moderate buy zone
    mod_buy = (raw_signal > adaptive_threshold) & (raw_signal <= 1.2)
    # Neutral zone
    neutral = (raw_signal >= -adaptive_threshold) & (raw_signal <= adaptive_threshold)
    # Moderate sell zone
    mod_sell = (raw_signal < -adaptive_threshold) & (raw_signal >= -1.2)
    # Strong sell zone (requires volume confirmation for high conviction)
    strong_sell = (raw_signal < -1.2) & (vol_confirmation > 1.2)

    position[strong_buy] = 3.0
    position[mod_buy] = 1.5
    position[mod_sell] = -1.5
    position[strong_sell] = -3.0

    # In neutral zone, hold previous position to reduce whipsaws
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)

    # Enforce minimum holding period of 12 hours
    position_changed = position.diff().abs() > 0.1
    hold_mask = position_changed.rolling(12).sum() > 0
    position = position.where(hold_mask, position.shift(1))

    # Apply volume multiplier
    position = position * vol_multiplier

    # Reduce leverage in high volatility
    position[high_vol] = position[high_vol] * 0.7

    # Apply momentum-based leverage scaling
    momentum_factor = momentum_strength / momentum_strength.rolling(50).quantile(0.8)
    momentum_factor = momentum_factor.clip(0.5, 2.0)
    position = position * momentum_factor

    # Final clipping
    position = position.clip(-3.0, 3.0)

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