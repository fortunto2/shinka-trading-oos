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
    Calculate enhanced volume and funding rate driven position signal with adaptive hysteresis.

    This strategy focuses on:
    1. Enhanced volume flow analysis using OBV divergences with minimum price moves
    2. Funding rate extremes indicating overleveraged positions with trend confirmation
    3. Adaptive hysteresis zones to reduce whipsaws and fee drag based on volatility
    4. Multi-tiered position sizing based on signal strength combinations
    5. Volatility-adjusted leverage scaling

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Enhanced Volume Flow Analysis using OBV
    obv = vbt.OBV.run(close, volume).obv

    # OBV slope for trend detection with longer period for stability
    obv_slope_period = 30
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=15).mean()

    # Price slope for comparison
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=15).mean()

    # Minimum price move requirement to filter out noise
    min_price_move = 0.02  # Require at least 2% move for valid divergence
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close.rolling(obv_slope_period).mean()

    # Enhanced divergence signals with price move confirmation
    bullish_div = (obv_slope_smooth > 0) & (price_slope_smooth < 0) & (price_range > min_price_move)
    bearish_div = (obv_slope_smooth < 0) & (price_slope_smooth > 0) & (price_range > min_price_move)

    # Volume confirmation with different thresholds
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > (vol_ma * 1.8)  # Increased threshold for stronger confirmation
    vol_weak = volume < (vol_ma * 0.5)   # Reduced threshold for weaker confirmation

    # 2. Enhanced Funding Rate Analysis
    funding_ma = funding_rate.rolling(24).mean()  # 24-hour average
    funding_std = funding_rate.rolling(24).std()

    # Extreme funding rates indicating overleveraged positions
    funding_extreme_long = funding_rate > (funding_ma + 2 * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - 2 * funding_std)

    # Funding rate trend reversal signal with price confirmation
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma) & (close < close.ewm(span=20).mean())
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma) & (close > close.ewm(span=20).mean())

    # 3. Price Momentum Filter with multi-tier confirmation
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()

    # Multi-tier trend confirmation
    price_trend_bull = (ema_8 > ema_21) & (ema_21 > ema_50) & (close > ema_50)
    price_trend_bear = (ema_8 < ema_21) & (ema_21 < ema_50) & (close < ema_50)

    # Additional momentum confirmation
    price_above_high = close > high.rolling(50).max().shift(1)
    price_below_low = close < low.rolling(50).min().shift(1)

    # Momentum strength with normalization
    momentum_ratio = ema_8 / ema_50
    momentum_strength = (momentum_ratio - 1).abs()
    momentum_confirmed = momentum_strength > momentum_strength.rolling(30).quantile(0.7)

    # 4. Adaptive Volatility Filter
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_norm = atr / close
    vol_threshold = atr_norm.rolling(50).quantile(0.8)
    high_vol = atr_norm > vol_threshold

    # Adaptive hysteresis based on volatility
    base_threshold = 0.5
    vol_adjustment = atr_norm / atr_norm.rolling(50).median()
    adaptive_threshold = base_threshold * (1 + vol_adjustment.clip(0.5, 2.0))

    # 5. Composite Signal Generation with Multi-Tiered Position Sizing
    # Base signal components with weights
    obv_signal = pd.Series(0.0, index=df.index)
    obv_signal[bullish_div] = 1.2  # Increased weight
    obv_signal[bearish_div] = -1.2

    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_extreme_long] = -1.8  # Increased weight for fade signals
    funding_signal[funding_extreme_short] = 1.8
    funding_signal[funding_reversal_bull] = 0.6
    funding_signal[funding_reversal_bear] = -0.6

    price_signal = pd.Series(0.0, index=df.index)
    price_signal[price_trend_bull] = 1.0
    price_signal[price_trend_bear] = -1.0
    price_signal[price_above_high & momentum_confirmed] = 0.8
    price_signal[price_below_low & momentum_confirmed] = -0.8

    # Volume confirmation multiplier
    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.4  # Increased multiplier
    vol_multiplier[vol_weak] = 0.5   # Reduced multiplier

    # Combined signal
    raw_signal = obv_signal + funding_signal + price_signal

    # Multi-tiered position sizing with adaptive hysteresis
    position = pd.Series(0.0, index=df.index)

    # Dynamic thresholds based on volatility
    strong_buy_threshold = adaptive_threshold * 1.8
    mod_buy_threshold = adaptive_threshold * 0.8
    mod_sell_threshold = adaptive_threshold * 0.8
    strong_sell_threshold = adaptive_threshold * 1.8

    # Strong buy zone
    strong_buy = raw_signal > strong_buy_threshold
    # Moderate buy zone
    mod_buy = (raw_signal > mod_buy_threshold) & (raw_signal <= strong_buy_threshold)
    # Neutral zone
    neutral = (raw_signal >= -mod_sell_threshold) & (raw_signal <= mod_buy_threshold)
    # Moderate sell zone
    mod_sell = (raw_signal < -mod_sell_threshold) & (raw_signal >= -strong_sell_threshold)
    # Strong sell zone
    strong_sell = raw_signal < -strong_sell_threshold

    position[strong_buy] = 3.0
    position[mod_buy] = 1.8
    position[mod_sell] = -1.8
    position[strong_sell] = -3.0

    # In neutral zone, hold previous position to reduce whipsaws
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)

    # Apply volume multiplier
    position = position * vol_multiplier

    # Reduce leverage in high volatility with smoother transition
    vol_reduction = 1 - (atr_norm / atr_norm.rolling(50).quantile(0.9)).clip(0, 0.5)
    position = position * vol_reduction

    # Apply momentum-based leverage scaling with caps
    momentum_factor = 1 + (momentum_strength / momentum_strength.rolling(50).std()).clip(0, 1)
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