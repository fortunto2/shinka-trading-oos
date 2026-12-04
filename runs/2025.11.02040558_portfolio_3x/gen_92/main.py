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
    Calculate adaptive multi-asset position signal with volatility-dependent parameters.

    This strategy features:
    1. Asset classification by volatility profile for customized parameters
    2. Multi-dimensional divergence analysis (OBV + RSI)
    3. Volatility-adaptive hysteresis thresholds
    4. Asset-specific minimum price move requirements
    5. Volatility-smoothed momentum scaling
    6. Minimum holding period enforcement to reduce fees

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Calculate volatility profile to determine asset type
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()

    # Classify asset type based on volatility profile
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03

    # Set asset-specific parameters
    if is_btc:
        # BTC parameters - longest periods for least volatile asset
        obv_slope_period = 40
        min_price_move = 0.025  # 2.5% minimum move for BTC divergences
        hysteresis_base = 0.5
        min_hold_period = 24
        momentum_scale = 0.7  # Less aggressive scaling for BTC
    elif is_eth:
        # ETH parameters - optimized for responsiveness
        obv_slope_period = 30
        min_price_move = 0.018
        hysteresis_base = 0.35
        min_hold_period = 15
        momentum_scale = 1.0
    else:  # SOL
        # SOL parameters - shortest periods for most volatile asset
        obv_slope_period = 25
        min_price_move = 0.015
        hysteresis_base = 0.3
        min_hold_period = 12
        momentum_scale = 1.3  # More aggressive scaling for SOL

    # 2. Multi-dimensional divergence analysis

    # OBV-based divergence
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=12).mean()

    # Price slope for comparison
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=12).mean()

    # Price range for valid divergence requirement
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close

    # Enhanced divergence signals with minimum price move filter
    bullish_div = (
        (obv_slope_smooth > 0) &
        (price_slope_smooth < 0) &
        (price_range > min_price_move)
    )
    bearish_div = (
        (obv_slope_smooth < 0) &
        (price_slope_smooth > 0) &
        (price_range > min_price_move)
    )

    # RSI-based divergence (additional confirmation layer)
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_slope = (rsi - rsi.shift(14)) / 14
    rsi_price_slope = (close - close.shift(14)) / 14

    bullish_rsi_div = (rsi_slope > 0) & (rsi < 30) & (rsi_price_slope < 0) & (price_range > min_price_move * 0.8)
    bearish_rsi_div = (rsi_slope < 0) & (rsi > 70) & (rsi_price_slope > 0) & (price_range > min_price_move * 0.8)

    # 3. Funding Rate Analysis with price confirmation
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()

    # Refined funding band multipliers per asset
    funding_band_multiplier = 2.6 if is_btc else (2.5 if is_eth else 2.4)

    # Boost reversal signals for ETH
    funding_reversal_weight = 1.0
    if is_eth:
        funding_reversal_weight = 1.2
    funding_extreme_long = funding_rate > (funding_ma + funding_band_multiplier * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - funding_band_multiplier * funding_std)

    # Funding-reversal with price confirmation (only trade reversal if price confirms)
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma) & (close < close.ewm(span=20).mean())
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma) & (close > close.ewm(span=20).mean())

    # 4. Momentum and Trend Filter
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean() if not is_sol else close.ewm(span=40).mean()

    # MACD Confirmation
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist

    # Multi-tier trend confirmation with MACD
    price_trend_bull = (ema_8 > ema_21) & (
        ema_21 > ema_50 if not is_sol else
        (ema_21 > ema_50) & (ema_8 > (ema_50 * 0.98))
    ) & (macd_hist > 0)
    price_trend_bear = (ema_8 < ema_21) & (
        ema_21 < ema_50 if not is_sol else
        (ema_21 < ema_50) & (ema_8 < (ema_50 * 1.02))
    ) & (macd_hist < 0)

    # Momentum strength with normalization
    momentum_ratio = ema_8 / ema_50
    momentum_strength = (momentum_ratio - 1)

    # Long-term trend indicators
    ema_100 = close.ewm(span=100, min_periods=50).mean()
    ema_100_slope = ema_100.diff(5)

    long_trend_bull = (close > ema_100) & (ema_100_slope > 0)
    long_trend_bear = (close < ema_100) & (ema_100_slope < 0)

    # 5. Volatility-based Adaptive Hysteresis

    # Calculate current volatility regime
    vol_window = 60 if is_btc else (50 if is_eth else 40)
    vol_median = atr_pct.rolling(vol_window).median()
    vol_factor = atr_pct / vol_median.replace(0, np.nan).fillna(method='bfill')

    # Dynamic threshold adjustment based on volatility
    vol_adjusted_threshold = hysteresis_base * vol_factor.clip(0.6, 1.5)

    # Calculate signal strength with multi-indicator weights
    div_signal = pd.Series(0.0, index=df.index)
    div_signal[bullish_div] += 0.8
    div_signal[bearish_div] -= 0.8
    div_signal[bullish_rsi_div] += 0.7
    div_signal[bearish_rsi_div] -= 0.7

    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_extreme_long] = -1.0
    funding_signal[funding_extreme_short] = 1.0
    funding_signal[funding_reversal_bull] = 0.4 * funding_reversal_weight
    funding_signal[funding_reversal_bear] = -0.4 * funding_reversal_weight

    price_signal = pd.Series(0.0, index=df.index)
    price_signal[price_trend_bull] = 0.7
    price_signal[price_trend_bear] = -0.7

    raw_signal = div_signal + funding_signal + price_signal

    # 6. Position determination with adaptive thresholds
    position = pd.Series(0.0, index=df.index)

    # Strong signal zones (scaled by asset type)
    strong_signal_multiplier = 1.3 * (0.9 if is_btc else (1.0 if is_eth else 1.2))

    strong_buy = raw_signal > (strong_signal_multiplier)
    strong_sell = raw_signal < (-strong_signal_multiplier)
    mod_buy = (raw_signal > vol_adjusted_threshold) & (raw_signal <= strong_signal_multiplier)
    mod_sell = (raw_signal < -vol_adjusted_threshold) & (raw_signal >= -strong_signal_multiplier)

    position[strong_buy] = 3.0
    position[strong_sell] = -3.0
    position[mod_buy] = 1.8
    position[mod_sell] = -1.8

    # Neutral zone handling - hold previous position instead of going neutral
    position[(raw_signal >= -vol_adjusted_threshold) & (raw_signal <= vol_adjusted_threshold)] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)

    # 7. Risk management enhancements

    # Volatility-based position sizing
    vol_reduction = 1 - (atr_pct / atr_pct.rolling(50).quantile(0.9)).clip(0, 0.5)
    position = position * vol_reduction

    # Momentum-based position scaling with asset-specific adjustment
    momentum_factor = 1 + (abs(momentum_strength) * momentum_scale).clip(0, 1.5)  # Increased cap to 1.5
    position = position * momentum_factor

    # Long-term trend boost factor
    trend_boost = pd.Series(1.0, index=df.index)
    if is_btc:
        # Conservative boost for BTC
        trend_boost.loc[(position > 0) & long_trend_bull] = 1.25
        trend_boost.loc[(position < 0) & long_trend_bear] = 1.25
    else:
        # More aggressive for ETH and SOL
        trend_boost.loc[(position > 0) & long_trend_bull] = 1.35
        trend_boost.loc[(position < 0) & long_trend_bear] = 1.35

    position = position * trend_boost

    # Additional BTC-specific features
    if is_btc:
        # Volatility breakout strategy
        atr_ma = atr_pct.rolling(20).mean()
        atr_std = atr_pct.rolling(20).std()
        vol_breakout = atr_pct > (atr_ma + 2 * atr_std)

        # Boost position during volatility breakouts with momentum
        breakout_boost = pd.Series(1.0, index=df.index)
        breakout_boost[vol_breakout & (momentum_strength.abs() > 0.02)] = 1.3
        position = position * breakout_boost

        # Trailing stop protection
        price_drop = (close / close.rolling(24).max() - 1) < -0.025
        price_rise = (close / close.rolling(24).min() - 1) > 0.025
        position[(position > 0) & price_drop] = position[(position > 0) & price_drop] * 0.5
        position[(position < 0) & price_rise] = position[(position < 0) & price_rise] * 0.5

    # SOL-specific volatility breakout strategy
    if is_sol:
        # For SOL: volatility breakout strategy
        atr_90 = atr_pct.rolling(50).quantile(0.9)
        vol_breakout = atr_pct > atr_90
        # Volume surge confirmation (1.5x average volume)
        vol_ma = volume.rolling(20).mean()
        vol_surge = volume > vol_ma * 1.5
        # Momentum strength threshold
        strong_momentum = momentum_strength.abs() > 0.03

        breakout_boost = pd.Series(1.0, index=df.index)
        # Boost only when all conditions align
        breakout_boost[vol_breakout & vol_surge & strong_momentum] = 1.5
        position = position * breakout_boost

    # BTC-specific volatility breakout enhancement
    if is_btc:
        # Add volume confirmation to existing breakout strategy
        vol_ma = volume.rolling(20).mean()
        vol_surge = volume > vol_ma * 1.3
        breakout_boost[vol_breakout & vol_surge & (momentum_strength.abs() > 0.02)] = 1.4
        position = position * breakout_boost

    # 8. Trading frequency reduction
    # Minimum holding period to reduce whipsaws and fees
    position_changed = position.diff().abs() > 0.1
    hold_mask = position_changed.rolling(min_hold_period).sum() > 0
    position = position.where(hold_mask, position.shift(1))

    # Final smoothing and clipping
    position = position.ewm(span=2).mean()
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