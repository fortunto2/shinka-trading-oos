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
        ema_fast_span = 15
        ema_slow_span = 60
        strong_zone_threshold = 1.5
        neutral_zone_threshold = 0.5
        funding_weight = 0.8  # Less weight to funding signals
        vol_surge_threshold = 1.8
    elif is_eth:
        # ETH parameters (medium volatility)
        obv_slope_period = 35
        ema_fast_span = 12
        ema_slow_span = 50
        strong_zone_threshold = 1.2
        neutral_zone_threshold = 0.3
        funding_weight = 1.0
        vol_surge_threshold = 1.5
    else:  # SOL
        # SOL parameters (more volatile, needs more responsive signals)
        obv_slope_period = 25
        ema_fast_span = 10
        ema_slow_span = 40
        strong_zone_threshold = 1.0
        neutral_zone_threshold = 0.2
        funding_weight = 1.2  # More weight to funding signals
        vol_surge_threshold = 2.0

    # OBV slope for trend detection
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=12).mean()

    # Price slope for comparison
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=12).mean()

    # Divergence signals with minimum price move requirement
    min_price_move = 0.015  # Require at least 1.5% move for valid divergence
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close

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

    # Strong volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > (vol_ma * 1.5)
    # Use asset-specific volume surge threshold
    vol_surge = volume > (vol_ma * vol_surge_threshold)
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
    # Modified EMA periods to better capture BTC trends (larger moves)
    ema_fast = close.ewm(span=12).mean()   # Increased from 8 to 12 for BTC
    ema_slow = close.ewm(span=50).mean()   # Baseline for major trend
    # Use asset-specific EMA spans calculated earlier
    ema_fast = close.ewm(span=ema_fast_span).mean()
    ema_slow = close.ewm(span=ema_slow_span).mean()

    price_trend_bull = ema_fast > ema_slow
    price_trend_bear = ema_fast < ema_slow

    # Momentum strength using ratio for smoother calculation
    momentum_strength = (ema_fast / ema_slow).abs()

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
    # Apply asset-specific funding signal weighting
    funding_signal = funding_signal * funding_weight
    funding_signal[funding_reversal_bull] = 0.5 * funding_weight
    funding_signal[funding_reversal_bear] = -0.5 * funding_weight

    price_signal = pd.Series(0.0, index=df.index)
    price_signal[price_trend_bull] = 1.0
    price_signal[price_trend_bear] = -1.0

    # Volume confirmation multiplier
    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.3
    vol_multiplier[vol_weak] = 0.7

    # Combined signal with hysteresis zones
    raw_signal = obv_signal + funding_signal + price_signal

    # Apply hysteresis to reduce whipsaws
    position = pd.Series(0.0, index=df.index)

    # Strong buy zone
    strong_buy = raw_signal > 1.2
    # Moderate buy zone
    mod_buy = (raw_signal > 0.3) & (raw_signal <= strong_zone_threshold)
    # Neutral zone
    neutral = (raw_signal >= -neutral_zone_threshold) & (raw_signal <= neutral_zone_threshold)
    # Moderate sell zone
    mod_sell = (raw_signal < -neutral_zone_threshold) & (raw_signal >= -strong_zone_threshold)
    # Strong sell zone
    strong_sell = raw_signal < -strong_zone_threshold

    position[strong_buy] = 3.0
    position[mod_buy] = 1.5
    position[mod_sell] = -1.5
    position[strong_sell] = -3.0

    # In neutral zone, hold previous position to reduce whipsaws
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)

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