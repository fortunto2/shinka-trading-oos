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
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # 1. Asset-specific parameter tuning
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        hysteresis_band = 0.003  # 0.3% - tighter for BTC strong trends
        min_hold_periods = 10     # 10 hours minimum hold
        vol_surge_threshold = 1.5
        trend_strength_threshold = 2.0
        volatility_adjustment = 0.85
    elif avg_price > 1000:  # ETH
        hysteresis_band = 0.004
        min_hold_periods = 12
        vol_surge_threshold = 1.6
        trend_strength_threshold = 1.8
        volatility_adjustment = 0.9
    else:  # SOL
        hysteresis_band = 0.006
        min_hold_periods = 14
        vol_surge_threshold = 1.8
        trend_strength_threshold = 1.7
        volatility_adjustment = 0.95

    # 2. Core trend indicators
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()

    # EMA difference normalized by price
    ema_diff = (ema_fast - ema_slow) / close
    ema_bullish = (ema_diff > hysteresis_band)
    ema_bearish = (ema_diff < -hysteresis_band)

    # 3. Volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_threshold
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma

    # 4. Momentum confirmation
    momentum = close.pct_change(5)
    momentum_positive = momentum > 0
    momentum_negative = momentum < 0

    # 5. MACD for additional momentum confirmation
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_histogram = macd.hist
    macd_positive = macd_histogram > 0
    macd_negative = macd_histogram < 0

    # 6. Calculate enhanced trend confidence score (0-4)
    trend_score = pd.Series(0.0, index=df.index)

    # Base score for EMA crossover (1.0 point)
    trend_score[ema_bullish] += 1.0
    trend_score[ema_bearish] += 1.0

    # Volume confirmation adds 1 point
    trend_score[ema_bullish & vol_surge & obv_rising] += 1.0
    trend_score[ema_bearish & vol_surge & obv_falling] += 1.0

    # Momentum confirmation adds 1 point
    trend_score[ema_bullish & momentum_positive & macd_positive] += 1.0
    trend_score[ema_bearish & momentum_negative & macd_negative] += 1.0

    # BTC-specific enhancements with corrected RSI logic
    if avg_price > 10000:  # BTC
        # RSI for trend confirmation (improved thresholds)
        rsi = vbt.RSI.run(close, window=14).rsi
        rsi_bullish = (rsi > 30) & (rsi < 75)  # Broader range for bullish
        rsi_bearish = (rsi < 70) & (rsi > 25)  # Broader range for bearish

        trend_score[ema_bullish & rsi_bullish] += 0.5
        trend_score[ema_bearish & rsi_bearish] += 0.5

        # Trend exhaustion filter (corrected logic)
        distance_from_ema = (close - ema_slow) / ema_slow
        not_overbought = distance_from_ema < 0.15
        not_oversold = distance_from_ema > -0.15

        # Instead of reducing confidence, we just don't add the extra point
        trend_score[ema_bullish & ~not_overbought & (trend_score > 0)] = np.minimum(trend_score[ema_bullish & ~not_overbought & (trend_score > 0)], 3.0)
        trend_score[ema_bearish & ~not_oversold & (trend_score > 0)] = np.minimum(trend_score[ema_bearish & ~not_oversold & (trend_score > 0)], 3.0)

    # 7. Enhanced position calculation with exponential scaling
    position = pd.Series(0.0, index=df.index)

    # Exponential scaling based on trend confidence for stronger conviction signals
    position[ema_bullish] = MAX_LEVERAGE * (1 - np.exp(-trend_score[ema_bullish] * 0.8))
    position[ema_bearish] = -MAX_LEVERAGE * (1 - np.exp(-trend_score[ema_bearish] * 0.8))

    # 8. Volatility scaling with improved responsiveness
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # More aggressive scaling in high volatility, less penalty in low volatility
    vol_scale = np.where(vol_factor > 1.6, 0.7,
                        np.where(vol_factor > 1.3, 0.85,
                                np.where(vol_factor < 0.7, 1.1, 1.0)))
    position = position * vol_scale * volatility_adjustment

    # 9. Funding rate contrarian signals with enhanced timing
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        extreme_long = funding > (funding_ma + 0.00012)  # Dynamic threshold
        extreme_short = funding < (funding_ma - 0.00012)

        # Stronger contrarian adjustment with better timing
        strong_trend = ema_diff.abs() > (hysteresis_band * 0.7)

        # Only apply contrarian signals when trend is weak or confidence is low
        contrarian_condition = (~strong_trend) | (trend_score < trend_strength_threshold)

        position[extreme_long & contrarian_condition & (position > 0.5)] *= 0.3  # Drastically reduce longs
        position[extreme_long & contrarian_condition & (position <= 0)] = -MAX_LEVERAGE * 0.8  # Strong shorts

        position[extreme_short & contrarian_condition & (position < -0.5)] *= 0.3  # Drastically reduce shorts
        position[extreme_short & contrarian_condition & (position >= 0)] = MAX_LEVERAGE * 0.8  # Strong longs

    # 10. Improved minimum hold filter using vectorized operations
    # Create signal change indicator
    signal_change = position.diff().abs() > (MAX_LEVERAGE * 0.3)  # Significant position change
    hold_mask = pd.Series(False, index=df.index)

    # Apply minimum hold period using rolling window
    for i in range(min_hold_periods):
        hold_mask |= signal_change.shift(i).fillna(False)

    # Forward fill positions during hold periods
    position_ffilled = position.copy()
    for i in range(1, len(position)):
        if not hold_mask.iloc[i]:  # During hold period
            position_ffilled.iloc[i] = position_ffilled.iloc[i-1]

    position = position_ffilled

    # 11. Final neutral zone handling with stronger trend following
    # If still neutral, align with primary trend more aggressively
    trend_up = ema_fast > ema_slow
    weak_position = position.abs() < (MAX_LEVERAGE * 0.3)
    position[weak_position & trend_up] = MAX_LEVERAGE * 0.6
    position[weak_position & ~trend_up] = -MAX_LEVERAGE * 0.6

    # 12. Ensure we're always positioned (avoid true neutrality)
    zero_position = (position == 0)
    position[zero_position & trend_up] = MAX_LEVERAGE * 0.2
    position[zero_position & ~trend_up] = -MAX_LEVERAGE * 0.2

    # Clip to leverage limits
    position = position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)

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