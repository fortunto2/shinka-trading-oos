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

    # 0. Asset-specific parameters (BTC needs different handling)
    # Use the volatility to detect if it's BTC-like (low) or ETH/SOL-like (high)
    start_vol = atr_norm = vbt.ATR.run(high, low, close, window=14).atr / close
    long_term_vol = atr_norm.rolling(250).mean()
    is_btc_like = long_term_vol < 0.015  # Low volatility assets

    # Funding rate thresholds: wider for BTC
    funding_threshold_mult = 2.5 if is_btc_like else 2.0
    funding_rev_threshold = 0.00005 if is_btc_like else 0.0001

    # 1. Volume Weighted Average Price (VWAP) for breakouts
    vwap = (high + low + close).rolling(20).mean() * volume
    vwap = vwap.rolling(20).sum() / volume.rolling(20).sum()
    vap_break_bull = close > vwap * 1.01
    vap_break_bear = close < vwap * 0.99

    # Volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_break = volume > vol_ma * 1.8
    vol_dry = volume < vol_ma * 0.6

    # 2. Funding Rate Analysis (with asset-specific thresholds)
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()

    # Extreme funding rates
    funding_extreme_long = funding_rate > (funding_ma + funding_threshold_mult * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - funding_threshold_mult * funding_std)

    # Funding rate trend reversal signal
    funding_trend = (funding_rate - funding_rate.shift(8)).rolling(4).mean()
    funding_reversal_bull = (funding_trend > funding_rev_threshold)
    funding_reversal_bear = (funding_trend < -funding_rev_threshold)

    # 3. Price Momentum Filter (stronger weight for BTC)
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()

    price_trend_bull = (ema_8 > ema_21) & (ema_21 > ema_50)
    price_trend_bear = (ema_8 < ema_21) & (ema_21 < ema_50)

    # Price slope factor for momentum strength
    price_slope = (close - close.shift(12)) / close.shift(12)
    momentum_strength = (abs(price_slope * 100) + 0.5).clip(upper=3.0)  # 0.5-3.0 range

    # 4. Volatility Filter (already computed atr_norm previously)
    atr = start_vol * close  # We had already computed atr_norm earlier
    vol_threshold = atr_norm.rolling(100).quantile(0.85)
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

    # Combined signal with hysteresis zones (adjust weights for BTC)
    raw_signal = price_signal * 1.5  # Stronger weight for price trend

    # Asset-specific signal weighting
    if is_btc_like:
        # For BTC: reduce reversal signals, emphasize breakouts
        raw_signal += funding_signal * 0.7 + vap_break_bull * 2.0 - vap_break_bear * 2.0
    else:
        # For ETH/SOL: use standard signals
        raw_signal += funding_signal + vap_break_bull * 1.5 - vap_break_bear * 1.5

    # Apply hysteresis to reduce whipsaws
    position = pd.Series(0.0, index=df.index)

    # Strong buy zone
    strong_buy = raw_signal > 1.2
    # Moderate buy zone
    mod_buy = (raw_signal > 0.3) & (raw_signal <= 1.2)
    # Neutral zone
    neutral = (raw_signal >= -0.3) & (raw_signal <= 0.3)
    # Moderate sell zone
    mod_sell = (raw_signal < -0.3) & (raw_signal >= -1.2)
    # Strong sell zone
    strong_sell = raw_signal < -1.2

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