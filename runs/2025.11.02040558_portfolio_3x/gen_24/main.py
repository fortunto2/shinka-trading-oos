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
    Calculate enhanced multi-timeframe momentum and volume-driven position signal.

    This strategy focuses on:
    1. Multi-timeframe momentum alignment using OBV, RSI, and MACD
    2. Funding rate extremes indicating overleveraged positions
    3. Enhanced hysteresis zones to reduce whipsaws and fee drag
    4. Dynamic leverage based on signal strength and volatility confirmation

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Enhanced Volume Flow Analysis using OBV with RSI divergence
    obv = vbt.OBV.run(close, volume).obv

    # OBV slope for trend detection with optimized period for all assets
    obv_slope_period = 30
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=12).mean()

    # Price slope for comparison
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=12).mean()

    # Divergence signals with minimum price move requirement
    min_price_move = 0.018  # Slightly higher threshold for cleaner signals
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close

    bullish_obv_div = (
        (obv_slope_smooth > 0) &
        (price_slope_smooth < 0) &
        (price_range > min_price_move)
    )
    bearish_obv_div = (
        (obv_slope_smooth < 0) &
        (price_slope_smooth > 0) &
        (price_range > min_price_move)
    )

    # RSI divergence for additional confirmation
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_slope = rsi.diff(5)
    bullish_rsi_div = (rsi_slope > 0) & (price_slope < 0)
    bearish_rsi_div = (rsi_slope < 0) & (price_slope > 0)

    # Combined divergence confirmation
    bullish_div = bullish_obv_div & bullish_rsi_div
    bearish_div = bearish_obv_div & bearish_rsi_div

    # Strong volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > (vol_ma * 1.6)  # Increased threshold for stronger signals
    vol_weak = volume < (vol_ma * 0.6)

    # 2. Enhanced Funding Rate Analysis
    funding_ma = funding_rate.rolling(24).mean()  # 24-hour average
    funding_std = funding_rate.rolling(24).std()

    # Extreme funding rates indicating overleveraged positions
    funding_extreme_long = funding_rate > (funding_ma + 2.5 * funding_std)  # Increased threshold
    funding_extreme_short = funding_rate < (funding_ma - 2.5 * funding_std)

    # Funding rate trend reversal signal with price confirmation
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma) & (close < close.ewm(span=20).mean())
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma) & (close > close.ewm(span=20).mean())

    # 3. Multi-Timeframe Momentum Filter
    # 1-hour timeframe momentum
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()

    # Add EMA slope for trend strength
    ema_8_slope = ema_8.diff(5)
    ema_21_slope = ema_21.diff(5)

    # 4-hour timeframe momentum (approximated with 4-bar lookback for efficiency)
    close_4h = close.iloc[::4]  # Approximate 4-hour data
    ema_8_4h = close_4h.ewm(span=8).mean()
    ema_21_4h = close_4h.ewm(span=21).mean()

    # Interpolate back to 1-hour frequency
    ema_8_4h_interp = ema_8_4h.reindex(close.index, method='ffill')
    ema_21_4h_interp = ema_21_4h.reindex(close.index, method='ffill')

    # Multi-timeframe trend confirmation
    price_trend_bull = (
        (ema_8 > ema_21) &
        (ema_21 > ema_50) &
        (ema_8_slope > 0) &
        (ema_21_slope > 0) &
        (ema_8_4h_interp > ema_21_4h_interp)
    )
    price_trend_bear = (
        (ema_8 < ema_21) &
        (ema_21 < ema_50) &
        (ema_8_slope < 0) &
        (ema_21_slope < 0) &
        (ema_8_4h_interp < ema_21_4h_interp)
    )

    # MACD histogram confirmation
    macd = vbt.MACD.run(close, fast_window=12, slow_window=26, signal_window=9)
    macd_hist = macd.histogram
    macd_hist_slope = macd_hist.diff(3)

    macd_bull = (macd_hist > 0) & (macd_hist_slope > 0)
    macd_bear = (macd_hist < 0) & (macd_hist_slope < 0)

    # Combined momentum signals
    momentum_bull = price_trend_bull & macd_bull
    momentum_bear = price_trend_bear & macd_bear

    # Momentum strength using composite measure
    momentum_strength = ((ema_8 / ema_50 - 1) + (macd_hist / macd_hist.rolling(20).std() * 0.1)).abs()

    # 4. Enhanced Volatility Filter
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_norm = atr / close

    # Dual volatility thresholds for better filtering
    vol_threshold_high = atr_norm.rolling(50).quantile(0.85)  # High volatility threshold
    vol_threshold_low = atr_norm.rolling(50).quantile(0.20)   # Low volatility threshold
    high_vol = atr_norm > vol_threshold_high
    extremely_low_vol = atr_norm < vol_threshold_low

    # ATR confirmation filter
    atr_avg = atr.rolling(50).mean()
    volatility_ok = atr > atr_avg * 0.7  # Lower threshold for better signal inclusion

    # 5. Composite Signal Generation with Enhanced Scoring
    # Base signal components with weighted contributions
    obv_signal = pd.Series(0.0, index=df.index)
    obv_signal[bullish_div] = 1.2
    obv_signal[bearish_div] = -1.2

    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_extreme_long] = -2.0  # Stronger fade signal
    funding_signal[funding_extreme_short] = 2.0  # Stronger fade signal
    funding_signal[funding_reversal_bull] = 0.6
    funding_signal[funding_reversal_bear] = -0.6

    price_signal = pd.Series(0.0, index=df.index)
    price_signal[momentum_bull] = 1.0
    price_signal[momentum_bear] = -1.0

    # Volume confirmation multiplier
    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.4
    vol_multiplier[vol_weak] = 0.6

    # Combined signal with weighting
    raw_signal = obv_signal + funding_signal + price_signal

    # Enhanced adaptive hysteresis based on volatility regime
    base_threshold = 0.5
    vol_factor = atr_norm / atr_norm.rolling(50).median()
    adaptive_threshold = base_threshold * vol_factor.clip(0.7, 1.3)

    # Apply hysteresis to reduce whipsaws
    position = pd.Series(0.0, index=df.index)

    # Strong buy zone
    strong_buy = (raw_signal > 1.5) & volatility_ok & ~extremely_low_vol
    # Moderate buy zone
    mod_buy = (raw_signal > adaptive_threshold) & (raw_signal <= 1.5) & volatility_ok & ~extremely_low_vol
    # Neutral zone
    neutral = (raw_signal >= -adaptive_threshold) & (raw_signal <= adaptive_threshold)
    # Moderate sell zone
    mod_sell = (raw_signal < -adaptive_threshold) & (raw_signal >= -1.5) & volatility_ok & ~extremely_low_vol
    # Strong sell zone
    strong_sell = (raw_signal < -1.5) & volatility_ok & ~extremely_low_vol

    position[strong_buy] = 3.0
    position[mod_buy] = 2.0
    position[mod_sell] = -2.0
    position[strong_sell] = -3.0

    # In neutral zone, hold previous position to reduce whipsaws
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)

    # Apply volume multiplier
    position = position * vol_multiplier

    # Reduce leverage in high volatility but increase in strong trends
    position[high_vol] = position[high_vol] * 0.6
    position[momentum_bull & ~high_vol] = position[momentum_bull & ~high_vol] * 1.2
    position[momentum_bear & ~high_vol] = position[momentum_bear & ~high_vol] * 1.2

    # Apply momentum-based leverage scaling with caps
    momentum_factor = 1 + (momentum_strength / momentum_strength.rolling(50).quantile(0.8)).clip(0, 1)
    position = position * momentum_factor

    # Intelligent position holding based on signal strength
    position_changed = position.diff().abs() > 0.2
    strong_signal = raw_signal.abs() > 1.5
    weak_signal = raw_signal.abs() < 0.8

    # Hold strong signals for longer, allow quick exits for weak signals
    hold_duration = pd.Series(18, index=df.index)  # Base duration
    hold_duration[strong_signal] = 24  # Longer hold for strong signals
    hold_duration[weak_signal] = 12    # Shorter hold for weak signals

    hold_mask = position_changed.rolling(hold_duration).sum() > 0
    position = position.where(hold_mask | (raw_signal.abs() > 2.5), position.shift(1))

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