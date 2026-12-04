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


def calculate_volume_signals(df: pd.DataFrame, asset_type: str) -> pd.DataFrame:
    """Calculate volume-based signals with asset-specific parameters."""
    close = df['close']
    volume = df['volume']
    
    # Asset-specific parameters
    if asset_type == 'btc':
        obv_slope_period = 45
        min_price_move = 0.025
        vol_threshold_mult = 1.6
    elif asset_type == 'eth':
        obv_slope_period = 35
        min_price_move = 0.02
        vol_threshold_mult = 1.7
    else:  # sol
        obv_slope_period = 25
        min_price_move = 0.015
        vol_threshold_mult = 1.8

    # OBV analysis
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=12).mean()

    # Price slope for comparison
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=12).mean()

    # Price move requirement
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close

    # Divergence signals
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

    # Volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > (vol_ma * vol_threshold_mult)
    vol_weak = volume < (vol_ma * 0.6)

    # Create signal DataFrame
    signals = pd.DataFrame(index=df.index)
    signals['bullish_div'] = bullish_div.astype(float)
    signals['bearish_div'] = bearish_div.astype(float)
    signals['vol_surge'] = vol_surge.astype(float)
    signals['vol_weak'] = vol_weak.astype(float)
    
    return signals


def calculate_funding_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate funding rate-based signals."""
    funding_rate = df['funding_rate']
    
    # Funding analysis
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()

    # Extreme funding rates
    funding_extreme_long = funding_rate > (funding_ma + 2.5 * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - 2.5 * funding_std)

    # Funding trend reversal
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma)
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma)

    # Create signal DataFrame
    signals = pd.DataFrame(index=df.index)
    signals['funding_extreme_long'] = funding_extreme_long.astype(float)
    signals['funding_extreme_short'] = funding_extreme_short.astype(float)
    signals['funding_reversal_bull'] = funding_reversal_bull.astype(float)
    signals['funding_reversal_bear'] = funding_reversal_bear.astype(float)
    
    return signals


def calculate_momentum_signals(df: pd.DataFrame, asset_type: str) -> pd.DataFrame:
    """Calculate momentum-based signals with asset-specific parameters."""
    close = df['close']
    
    # Asset-specific EMA periods
    if asset_type == 'btc':
        fast, mid, slow = 10, 25, 60
    elif asset_type == 'eth':
        fast, mid, slow = 8, 21, 50
    else:  # sol
        fast, mid, slow = 6, 18, 45

    # Multi-timeframe momentum
    ema_fast = close.ewm(span=fast).mean()
    ema_mid = close.ewm(span=mid).mean()
    ema_slow = close.ewm(span=slow).mean()

    # EMA slopes
    ema_fast_slope = ema_fast.diff(5)
    ema_mid_slope = ema_mid.diff(5)
    ema_slow_slope = ema_slow.diff(5)

    # Trend confirmation
    price_trend_bull = (
        (ema_fast > ema_mid) &
        (ema_mid > ema_slow) &
        (ema_fast_slope > 0) &
        (ema_mid_slope > 0) &
        (ema_slow_slope > 0)
    )
    price_trend_bear = (
        (ema_fast < ema_mid) &
        (ema_mid < ema_slow) &
        (ema_fast_slope < 0) &
        (ema_mid_slope < 0) &
        (ema_slow_slope < 0)
    )

    # MACD confirmation
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_histogram = macd.hist
    macd_confirmed_bull = macd_histogram > 0
    macd_confirmed_bear = macd_histogram < 0

    # Combined momentum signals
    momentum_bull = price_trend_bull & macd_confirmed_bull
    momentum_bear = price_trend_bear & macd_confirmed_bear

    # Momentum strength
    momentum_ratio = ema_fast / ema_slow
    momentum_strength = (momentum_ratio - 1).abs()

    # Create signal DataFrame
    signals = pd.DataFrame(index=df.index)
    signals['momentum_bull'] = momentum_bull.astype(float)
    signals['momentum_bear'] = momentum_bear.astype(float)
    signals['momentum_strength'] = momentum_strength
    
    return signals


def calculate_volatility_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate volatility metrics for risk management."""
    close = df['close']
    high = df['high']
    low = df['low']
    
    # ATR-based volatility
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    
    # Volatility percentiles
    vol_low = atr_pct.rolling(50).quantile(0.2)
    vol_med = atr_pct.rolling(50).quantile(0.5)
    vol_high = atr_pct.rolling(50).quantile(0.8)
    
    # Volatility regime
    low_vol = atr_pct < vol_med
    high_vol = atr_pct > vol_high
    
    # Create metrics DataFrame
    metrics = pd.DataFrame(index=df.index)
    metrics['atr_pct'] = atr_pct
    metrics['vol_low'] = low_vol.astype(float)
    metrics['vol_high'] = high_vol.astype(float)
    metrics['vol_factor'] = (atr_pct / vol_med).clip(0.5, 2.0)
    
    return metrics


def combine_signals(volume_signals: pd.DataFrame, 
                   funding_signals: pd.DataFrame, 
                   momentum_signals: pd.DataFrame,
                   volatility_metrics: pd.DataFrame,
                   asset_type: str) -> pd.Series:
    """Combine all signals with weighted evidence approach."""
    
    # Signal weights by asset type
    if asset_type == 'btc':
        weights = {
            'volume': 0.3,
            'funding': 0.3,
            'momentum': 0.4
        }
    elif asset_type == 'eth':
        weights = {
            'volume': 0.25,
            'funding': 0.35,
            'momentum': 0.4
        }
    else:  # sol
        weights = {
            'volume': 0.2,
            'funding': 0.4,
            'momentum': 0.4
        }

    # Volume signal score
    vol_score = (
        volume_signals['bullish_div'] * 1.0 +
        volume_signals['vol_surge'] * 0.5 -
        volume_signals['bearish_div'] * 1.0 -
        volume_signals['vol_weak'] * 0.5
    )

    # Funding signal score
    fund_score = (
        funding_signals['funding_extreme_short'] * 1.5 -
        funding_signals['funding_extreme_long'] * 1.5 +
        funding_signals['funding_reversal_bull'] * 0.7 -
        funding_signals['funding_reversal_bear'] * 0.7
    )

    # Momentum signal score
    mom_score = (
        momentum_signals['momentum_bull'] * 1.0 -
        momentum_signals['momentum_bear'] * 1.0
    ) * (1 + momentum_signals['momentum_strength'].clip(0, 1))

    # Weighted composite score
    composite_score = (
        weights['volume'] * vol_score +
        weights['funding'] * fund_score +
        weights['momentum'] * mom_score
    )

    return composite_score


def calculate_position_targets(composite_score: pd.Series, 
                              volatility_metrics: pd.DataFrame,
                              asset_type: str) -> pd.Series:
    """Calculate final position targets with adaptive hysteresis."""
    
    # Asset-specific thresholds
    if asset_type == 'btc':
        base_threshold = 0.4
        strong_threshold = 1.2
        min_hold = 20
    elif asset_type == 'eth':
        base_threshold = 0.35
        strong_threshold = 1.0
        min_hold = 16
    else:  # sol
        base_threshold = 0.3
        strong_threshold = 0.8
        min_hold = 12

    # Adaptive thresholds based on volatility
    adaptive_threshold = base_threshold * volatility_metrics['vol_factor']
    
    # Position mapping
    position = pd.Series(0.0, index=composite_score.index)
    
    # Strong signals
    strong_buy = composite_score > strong_threshold
    strong_sell = composite_score < -strong_threshold
    
    # Moderate signals
    mod_buy = (composite_score > adaptive_threshold) & (composite_score <= strong_threshold)
    mod_sell = (composite_score < -adaptive_threshold) & (composite_score >= -strong_threshold)
    
    # Neutral zone
    neutral = (composite_score >= -adaptive_threshold) & (composite_score <= adaptive_threshold)
    
    # Assign positions
    position[strong_buy] = 3.0
    position[mod_buy] = 1.8
    position[mod_sell] = -1.8
    position[strong_sell] = -3.0
    
    # In neutral zone, hold previous position
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)
    
    # Minimum holding period
    position_changed = position.diff().abs() > 0.1
    hold_mask = position_changed.rolling(min_hold).sum() > 0
    position = position.where(hold_mask, position.shift(1))
    
    # Volatility-based leverage adjustment
    vol_reduction = 1 - volatility_metrics['vol_high'] * 0.4
    position = position * vol_reduction
    
    # Final clipping
    position = position.clip(-3.0, 3.0)
    
    return position


def calculate_simple_signals(df: pd.DataFrame) -> pd.Series:
    """
    Calculate enhanced position signals using modular component approach.
    
    This strategy uses:
    1. Component-based signal generation (volume, funding, momentum)
    2. Weighted evidence combination
    3. Asset-specific parameter tuning
    4. Adaptive hysteresis with volatility adjustment
    5. Volatility-aware position sizing
    
    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # Determine asset type based on volatility
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()
    
    if avg_atr_pct < 0.02:
        asset_type = 'btc'
    elif avg_atr_pct < 0.03:
        asset_type = 'eth'
    else:
        asset_type = 'sol'

    # Calculate component signals
    volume_signals = calculate_volume_signals(df, asset_type)
    funding_signals = calculate_funding_signals(df)
    momentum_signals = calculate_momentum_signals(df, asset_type)
    volatility_metrics = calculate_volatility_metrics(df)
    
    # Combine signals
    composite_score = combine_signals(
        volume_signals, 
        funding_signals, 
        momentum_signals,
        volatility_metrics,
        asset_type
    )
    
    # Calculate final positions
    position = calculate_position_targets(
        composite_score,
        volatility_metrics,
        asset_type
    )
    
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