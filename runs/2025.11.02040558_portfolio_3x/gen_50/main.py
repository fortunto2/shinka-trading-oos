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
    Calculate enhanced volume and funding rate driven position signal.

    This strategy focuses on:
    1. Enhanced volume flow analysis using OBV divergences with stricter filters
    2. Improved funding rate analysis with momentum confirmation
    3. Multi-timeframe momentum with slope confirmation
    4. Adaptive hysteresis zones based on volatility
    5. Dynamic leverage based on signal strength and volatility

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # Calculate asset volatility profile to determine appropriate parameters
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()

    # Determine asset type based on volatility profile
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03

    # Set asset-specific parameters
    if is_btc:
        # BTC parameters (less volatile, needs less sensitive signals)
        obv_slope_period = 40
        min_price_move = 0.025
        hysteresis_base = 0.5
        min_hold_period = 24
    elif is_eth:
        # ETH parameters (medium volatility)
        obv_slope_period = 35
        min_price_move = 0.02
        hysteresis_base = 0.4
        min_hold_period = 18
    else:  # SOL
        # SOL parameters (more volatile, needs more responsive signals)
        obv_slope_period = 25
        min_price_move = 0.015
        hysteresis_base = 0.3
        min_hold_period = 12

    # 1. Enhanced Volume Flow Analysis using OBV
    obv = vbt.OBV.run(close, volume).obv

    # Use period appropriate for asset volatility
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=12).mean()

    # Price slope for comparison
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=12).mean()

    # Price move requirement adjusted for asset volatility
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close

    # Enhanced divergence signals with stricter filters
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

    # Stronger volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > (vol_ma * 1.8)  # Higher threshold for stronger confirmation
    vol_weak = volume < (vol_ma * 0.6)   # Lower threshold for weaker confirmation

    # 2. Enhanced Funding Rate Analysis
    funding_ma = funding_rate.rolling(24).mean()  # 24-hour average
    funding_std = funding_rate.rolling(24).std()

    # Wider bands for extreme funding rates to catch more significant events
    funding_extreme_long = funding_rate > (funding_ma + 3 * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - 3 * funding_std)

    # Funding rate trend reversal signal with momentum confirmation
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma) & (close < close.ewm(span=20).mean())
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma) & (close > close.ewm(span=20).mean())

    # 3. Multi-Timeframe Momentum Filter with MACD enhancement
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()

    # Add EMA slope for stronger trend confirmation
    ema_8_slope = ema_8.diff(5)
    ema_21_slope = ema_21.diff(5)
    ema_50_slope = ema_50.diff(5)

    # MACD for additional momentum confirmation
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_histogram = macd.hist
    macd_confirmed_bull = macd_histogram > 0
    macd_confirmed_bear = macd_histogram < 0

    # RSI for additional momentum confirmation
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bull = rsi > 50
    rsi_bear = rsi < 50

    # Multi-tier trend confirmation for stronger signals
    price_trend_bull = (
        (ema_8 > ema_21) &
        (ema_21 > ema_50) &
        (ema_8_slope > 0) &
        (ema_21_slope > 0) &
        (ema_50_slope > 0) &
        macd_confirmed_bull &
        rsi_bull
    )
    price_trend_bear = (
        (ema_8 < ema_21) &
        (ema_21 < ema_50) &
        (ema_8_slope < 0) &
        (ema_21_slope < 0) &
        (ema_50_slope < 0) &
        macd_confirmed_bear &
        rsi_bear
    )

    # Enhanced momentum strength with multiple indicators
    ema_momentum = (ema_8 / ema_50 - 1)
    macd_momentum = macd_histogram / macd_histogram.rolling(50).std()
    rsi_momentum = (rsi - 50) / 50

    # Combined momentum with adaptive weighting
    momentum_strength = (
        0.4 * ema_momentum.abs() +
        0.4 * macd_momentum.abs() +
        0.2 * rsi_momentum.abs()
    )

    # 4. Volatility Filter
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_norm = atr / close
    vol_threshold = atr_norm.rolling(50).quantile(0.85)  # Higher threshold for volatility filter
    high_vol = atr_norm > vol_threshold

    # 5. Composite Signal Generation with Enhanced Hysteresis
    # Base signal components with adjusted weights
    obv_signal = pd.Series(0.0, index=df.index)
    obv_signal[bullish_div] = 1.2
    obv_signal[bearish_div] = -1.2

    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_extreme_long] = -2.0  # Stronger fade signal
    funding_signal[funding_extreme_short] = 2.0  # Stronger fade signal
    funding_signal[funding_reversal_bull] = 0.6
    funding_signal[funding_reversal_bear] = -0.6

    price_signal = pd.Series(0.0, index=df.index)
    price_signal[price_trend_bull] = 1.0
    price_signal[price_trend_bear] = -1.0

    # Volume confirmation multiplier
    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.4  # Higher multiplier for strong volume
    vol_multiplier[vol_weak] = 0.6   # Lower multiplier for weak volume

    # Combined signal
    raw_signal = obv_signal + funding_signal + price_signal

    # Enhanced adaptive hysteresis based on volatility and momentum
    vol_factor = atr_norm / atr_norm.rolling(50).median()
    momentum_confidence = momentum_strength / momentum_strength.rolling(20).quantile(0.8)

    # Add regime detection for more intelligent hysteresis
    regime_indicator = pd.Series(0.0, index=df.index)
    high_vol_regime = atr_norm > atr_norm.rolling(100).quantile(0.7)
    low_vol_regime = atr_norm < atr_norm.rolling(100).quantile(0.3)
    regime_indicator[high_vol_regime] = 1.0
    regime_indicator[low_vol_regime] = -1.0

    # Dynamic threshold that adapts to market regimes
    regime_adjustment = 1 + (regime_indicator * 0.2)  # Up to 20% adjustment
    adaptive_threshold = hysteresis_base * vol_factor.clip(0.7, 1.3) * momentum_confidence.clip(0.8, 1.2) * regime_adjustment

    # Apply hysteresis to reduce whipsaws
    position = pd.Series(0.0, index=df.index)

    # Strong buy zone - requires extra confirmation for BTC due to its lower volatility
    strong_signal_multiplier = 1.4 * (1.2 if is_sol else (0.9 if is_btc else 1.0))
    strong_buy = raw_signal > (strong_signal_multiplier * (1.1 if is_btc else 1.0))
    # Moderate buy zone
    mod_buy = (raw_signal > adaptive_threshold) & (raw_signal <= strong_signal_multiplier)
    # Neutral zone
    neutral = (raw_signal >= -adaptive_threshold) & (raw_signal <= adaptive_threshold)
    # Moderate sell zone
    mod_sell = (raw_signal < -adaptive_threshold) & (raw_signal >= -strong_signal_multiplier)
    # Strong sell zone
    strong_sell = raw_signal < -(strong_signal_multiplier * (1.1 if is_btc else 1.0))

    position[strong_buy] = 3.0
    position[mod_buy] = 1.8
    position[mod_sell] = -1.8
    position[strong_sell] = -3.0

    # In neutral zone, hold previous position to reduce whipsaws
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)

    # Enforce minimum holding period based on asset volatility
    position_changed = position.diff().abs() > 0.1
    hold_mask = position_changed.rolling(min_hold_period).sum() > 0
    position = position.where(hold_mask, position.shift(1))

    # Apply volume multiplier
    position = position * vol_multiplier

    # Reduce leverage in high volatility with smoother transition
    vol_reduction = 1 - (atr_norm / atr_norm.rolling(50).quantile(0.95)).clip(0, 0.6)
    position = position * vol_reduction

    # Apply momentum-based leverage scaling with caps
    momentum_factor = 1 + (momentum_strength / momentum_strength.rolling(50).std()).clip(0, 1)
    position = position * momentum_factor

    # Enhanced funding rate analysis with additional contrarian signals
    # Look for funding rate mean reversion opportunities
    extreme_funding_duration = (funding_rate > funding_ma + funding_std).astype(int).rolling(12).sum()
    extended_extreme_long = extreme_funding_duration >= 6  # 6+ hours of extreme positive funding

    extreme_funding_duration_neg = (funding_rate < funding_ma - funding_std).astype(int).rolling(12).sum()
    extended_extreme_short = extreme_funding_duration_neg >= 6  # 6+ hours of extreme negative funding

    # Boost contrarian positions for extended extremes
    position[extended_extreme_long & (position < 0)] *= 1.2
    position[extended_extreme_short & (position > 0)] *= 1.2

    # Additional volatility-based position sizing for all assets during extreme conditions
    extreme_vol = atr_norm > atr_norm.rolling(50).quantile(0.95)
    position[extreme_vol & (position.abs() > 2.0)] *= 0.8  # Reduce large positions during extreme volatility

    # Prevent trading against very strong trends
    very_strong_trend_up = (ema_8 > ema_21) & (ema_21 > ema_50) & (ema_8_slope > ema_8_slope.rolling(20).mean() * 2)
    very_strong_trend_down = (ema_8 < ema_21) & (ema_21 < ema_50) & (ema_8_slope < ema_8_slope.rolling(20).mean() * 2)

    # Reduce counter-trend positions in very strong trends
    position[very_strong_trend_up & (position < 0)] *= 0.5
    position[very_strong_trend_down & (position > 0)] *= 0.5

    # Smooth position transitions to reduce trading frequency and fees
    position = position.ewm(span=3).mean()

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