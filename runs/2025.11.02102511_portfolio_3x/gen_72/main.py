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

    # Asset-specific parameter tuning
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        base_hysteresis_band = 0.004
        min_hold_periods = 14
        vol_surge_threshold = 1.7
        exhaustion_threshold = 0.12
        volatility_adjustment = 0.85
    elif avg_price > 1000:  # ETH
        base_hysteresis_band = 0.005
        min_hold_periods = 16
        vol_surge_threshold = 1.6
        exhaustion_threshold = 0.12
        volatility_adjustment = 0.8
    else:  # SOL
        base_hysteresis_band = 0.007
        min_hold_periods = 18
        vol_surge_threshold = 1.9
        exhaustion_threshold = 0.15
        volatility_adjustment = 0.75

    # Core trend indicators - EMA crossover with hysteresis
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    ema_diff = (ema_fast - ema_slow) / close

    # Adaptive hysteresis bands based on ATR
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_normalized = atr / close
    hysteresis_band = base_hysteresis_band * (1 + atr_normalized / atr_normalized.rolling(50).mean())

    # Define trend zones with hysteresis
    ema_bullish = (ema_diff > hysteresis_band)
    ema_bearish = (ema_diff < -hysteresis_band)
    neutral_zone = ~ema_bullish & ~ema_bearish

    # Enhanced volume confirmation system
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_threshold

    # OBV with slope analysis
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_slope = obv.diff(3)  # 3-period slope
    obv_rising = (obv > obv_ma) & (obv_slope > 0)
    obv_falling = (obv < obv_ma) & (obv_slope < 0)

    # Relative volume strength
    rel_vol_strength = volume / vol_ma

    # Momentum confirmation
    momentum = close.pct_change(5)
    momentum_positive = momentum > 0
    momentum_negative = momentum < 0

    # Calculate trend confidence score (0-3)
    trend_score = pd.Series(0.0, index=df.index)

    # Base score for EMA crossover
    trend_score[ema_bullish] = 1.0
    trend_score[ema_bearish] = 1.0

    # Volume confirmation adds 1 point (enhanced with relative volume strength)
    vol_confirmation = vol_surge & ((rel_vol_strength > 1.5) | (obv_slope.abs() > obv_slope.abs().rolling(20).quantile(0.8)))
    trend_score[ema_bullish & vol_confirmation & obv_rising] += 1.0
    trend_score[ema_bearish & vol_confirmation & obv_falling] += 1.0

    # Momentum confirmation adds 0.5 points
    trend_score[ema_bullish & momentum_positive] += 0.5
    trend_score[ema_bearish & momentum_negative] += 0.5

    # BTC-specific enhancements
    if avg_price > 10000:  # BTC
        # RSI for trend confirmation
        rsi = vbt.RSI.run(close, window=14).rsi
        rsi_bullish = (rsi > 40) & (rsi < 70)
        rsi_bearish = (rsi < 60) & (rsi > 30)

        trend_score[ema_bullish & rsi_bullish] += 0.5
        trend_score[ema_bearish & rsi_bearish] += 0.5

        # Trend exhaustion filter
        distance_from_ema = (close - ema_slow) / ema_slow
        not_overbought = distance_from_ema < exhaustion_threshold
        not_oversold = distance_from_ema > -exhaustion_threshold

        trend_score[ema_bullish & ~not_overbought] = 0.5
        trend_score[ema_bearish & ~not_oversold] = 0.5

    # Position calculation based on trend confidence
    position = pd.Series(0.0, index=df.index)

    # Bullish positions scaled by confidence
    position[ema_bullish] = trend_score[ema_bullish] * (MAX_LEVERAGE / 3.0)

    # Bearish positions scaled by confidence
    position[ema_bearish] = -trend_score[ema_bearish] * (MAX_LEVERAGE / 3.0)

    # Hold positions through neutral zones
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # Funding-based contra-trend positions
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_upper = funding.rolling(8).mean() * (1.3 if avg_price <1000 else 1.1)
        funding_lower = funding_upper * -1

        contra_bull = funding > funding_upper
        contra_bear = funding < funding_lower

        # Only apply contrarian when trend confidence is low
        low_confidence = trend_score < 1.5
        position[contra_bull & low_confidence & (position > 0)] *= 0.5
        position[contra_bull & low_confidence & (position <=0)] = -MAX_LEVERAGE * volatility_adjustment

        position[contra_bear & low_confidence & (position <0)] *= 0.5
        position[contra_bear & low_confidence & (position >=0)] = MAX_LEVERAGE * volatility_adjustment

    # Volatility-dependent leverage scaling
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct.rolling(50).mean()

    # Smooth scaling (sqrt diminishes effect of extreme volatility)
    vol_scale = np.minimum(1.0, 1 / np.sqrt(np.maximum(vol_factor, 0.5)))
    position = position * vol_scale * volatility_adjustment

    # Min holding period enforcement
    hold_counter = min_hold_periods
    current_position = 0
    position_final = pd.Series(0.0, index=close.index)

    for i in range(len(position)):
        if hold_counter > 0:
            position_final.iloc[i] = current_position
            hold_counter -= 1
        else:
            # Only change if position exceeds leverage threshold
            if abs(position.iloc[i]) > 1.0 and not neutral_zone.iloc[i]:
                current_position = position.iloc[i]
                hold_counter = min_hold_periods - 1
            position_final.iloc[i] = current_position

    # Mild trend following for unclassified periods
    no_position = (position_final == 0)
    position_final[no_position & (ema_diff > 0)] = MAX_LEVERAGE * 0.5
    position_final[no_position & (ema_diff <= 0)] = -MAX_LEVERAGE * 0.5

    return position_final.clip(-MAX_LEVERAGE, MAX_LEVERAGE)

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