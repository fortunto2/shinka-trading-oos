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

    # Asset-specific parameter tuning (simplified and optimized)
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        hysteresis_band = 0.005  # Wider to reduce whipsaws
        min_hold_periods = 14     # Longer hold to reduce trades
        vol_surge_threshold = 1.6
        exhaustion_threshold = 0.20  # Less sensitive to exhaustion
        volatility_adjustment = 0.85
    elif avg_price > 1000:  # ETH
        hysteresis_band = 0.006
        min_hold_periods = 16
        vol_surge_threshold = 1.7
        exhaustion_threshold = 0.14
        volatility_adjustment = 0.8
    else:  # SOL
        hysteresis_band = 0.008
        min_hold_periods = 18
        vol_surge_threshold = 2.0
        exhaustion_threshold = 0.12
        volatility_adjustment = 0.75

    # Core trend indicators - EMA crossover (8/21) with hysteresis (Gen6 inspired)
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    ema_diff = (ema_fast - ema_slow) / close

    # Define hysteresis zones to prevent whipsaws
    strong_bull = ema_diff > 0.003  # Gen6 best practice
    strong_bear = ema_diff < -0.003
    neutral_zone = (ema_diff >= -0.003) & (ema_diff <= 0.003)

    # Volume surge (x1.5 average) to confirm real breakouts (Gen6)
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5

    # OBV momentum flow validation (Gen6 edition)
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(5))  # 5-hour slope
    obv_accelerating = (obv_slope > 0) if 'BTC' or 'ETH' else (obv_slope > -obv_slope.std())  # Lower bar for SOL
    obv_decelerating = (obv_slope < 0) if 'BTC' or 'ETH' else (obv_slope < obv_slope.std())

    # Position calculation with volume surge confirmation (Gen6 pattern)
    position = pd.Series(0.0, index=df.index)

    # Strong signals only with volume surge (75% position initially)
    position[strong_bull & vol_surge & obv_accelerating] = MAX_LEVERAGE * 0.75
    position[strong_bear & vol_surge & obv_decelerating] = -MAX_LEVERAGE * 0.75

    # Moderate signals without volume surge (50% position)
    position[strong_bull & ~vol_surge] = MAX_LEVERAGE * 0.5
    position[strong_bear & ~vol_surge] = -MAX_LEVERAGE * 0.5

    # Hold positions through neutral zones (critical for fee efficiency)
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # Minimum hold filter to reduce whipsaws (extended periods)
    current_position = 0
    hold_counter = 0
    for i in range(len(position)):
        if hold_counter > 0:
            position.iloc[i] = current_position
            hold_counter -= 1
        elif abs(position.iloc[i]) > 0.5:
            current_position = position.iloc[i]
            hold_counter = min_hold_periods - 1

    # Funding rate contrarian signals (improved logic)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()

        # Dynamic thresholds based on standard deviation
        extreme_long = funding > (funding_ma + 2 * funding_std)
        extreme_short = funding < (funding_ma - 2 * funding_std)

        # Contrarian adjustment (only when trend confidence is low)
        position[extreme_long & ~ema_bullish] = -MAX_LEVERAGE * 0.8
        position[extreme_short & ~ema_bearish] = MAX_LEVERAGE * 0.8

    # Dynamic volatility scaling (based on Gen6)
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_ratio = atr_pct / atr_pct.rolling(50).mean()

    # Volatility factor: more responsive than old method
    vol_factor = np.where(vol_ratio > 1.5, 0.7,         # High volatility
                         np.where(vol_ratio > 1.3, 0.85, # Moderate volatility
                                 1.0))                  # Normal conditions

    position = position * vol_factor

    # Trend exhaustion filter (asset-specific thresholds)
    distance_from_ema = (close - ema_slow) / ema_slow
    overbought = distance_from_ema > exhaustion_threshold
    oversold = distance_from_ema < -exhaustion_threshold

    position[overbought & (position > 0)] *= 0.7
    position[oversold & (position < 0)] *= 0.7

    # Default position (more aggressive trend following)
    position[position == 0] = np.where(ema_fast > ema_slow,
                                     MAX_LEVERAGE * 0.9,
                                     -MAX_LEVERAGE * 0.9)

    # Final clip to leverage limits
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