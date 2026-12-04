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

    # Asset-specific parameter tuning based on volatility and liquidity characteristics
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        # BTC parameters optimized for stability and trend following
        hysteresis_band = 0.004
        vol_surge_threshold = 1.5
        exhaustion_threshold = 0.12
        rsi_bounds = (40, 60)  # Conservative RSI range for BTC
        signal_weights = {
            'ema': 0.3,
            'volume': 0.25,
            'momentum': 0.25,
            'rsi': 0.2
        }
    elif avg_price > 1000:  # ETH
        # ETH parameters optimized for responsiveness
        hysteresis_band = 0.005
        vol_surge_threshold = 1.6
        exhaustion_threshold = 0.14
        rsi_bounds = (45, 55)  # Balanced RSI range for ETH
        signal_weights = {
            'ema': 0.35,
            'volume': 0.2,
            'momentum': 0.25,
            'rsi': 0.2
        }
    else:  # SOL
        # SOL parameters optimized for volatility handling
        hysteresis_band = 0.007
        vol_surge_threshold = 1.8
        exhaustion_threshold = 0.16
        rsi_bounds = (42, 58)  # Wider RSI range for SOL's volatility
        signal_weights = {
            'ema': 0.3,
            'volume': 0.25,
            'momentum': 0.25,
            'rsi': 0.2
        }

    # Core trend indicators - EMA crossover (8/21)
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()

    # EMA difference normalized by price for consistent thresholding
    ema_diff = (ema_fast - ema_slow) / close
    
    # Trend signals with hysteresis
    ema_bullish = ema_diff > hysteresis_band
    ema_bearish = ema_diff < -hysteresis_band
    neutral_zone = ~ema_bullish & ~ema_bearish

    # Volume confirmation system
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_threshold
    
    # On-Balance Volume for flow confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma
    
    # Combined volume signal
    volume_bullish = vol_surge & obv_rising
    volume_bearish = vol_surge & obv_falling

    # Momentum confirmation with MACD
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_bullish = macd.hist > 0
    macd_bearish = macd.hist < 0

    # RSI for overbought/oversold conditions
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bullish = (rsi > rsi_bounds[0]) & (rsi < 100 - rsi_bounds[0])
    rsi_bearish = (rsi < 100 - rsi_bounds[1]) & (rsi > rsi_bounds[1])

    # Normalized signal scoring (0-1 range) for each component
    # EMA signal (0-1)
    ema_score = pd.Series(0.0, index=df.index)
    ema_score[ema_bullish] = (ema_diff[ema_bullish] / hysteresis_band).clip(0, 1)
    ema_score[ema_bearish] = -(ema_diff[ema_bearish] / hysteresis_band).clip(0, 1)
    
    # Volume signal (0-1)
    volume_score = pd.Series(0.0, index=df.index)
    volume_conditions = [
        (volume_bullish, 1.0),
        (vol_surge & ~obv_rising, 0.5),
        (~vol_surge & obv_rising, 0.5),
        (volume_bearish, -1.0),
        (vol_surge & ~obv_falling, -0.5),
        (~vol_surge & obv_falling, -0.5)
    ]
    for condition, value in volume_conditions:
        volume_score[condition] = value
    
    # Momentum signal (0-1)
    momentum_score = pd.Series(0.0, index=df.index)
    momentum_conditions = [
        (macd_bullish, 1.0),
        (macd_bearish, -1.0)
    ]
    for condition, value in momentum_conditions:
        momentum_score[condition] = value
    
    # RSI signal (0-1)
    rsi_normalized = (rsi - 50) / 50  # Normalize RSI to -1 to 1 range
    rsi_score = rsi_normalized.clip(-1, 1)

    # Combined confidence score using weighted components
    confidence_score = (
        signal_weights['ema'] * ema_score +
        signal_weights['volume'] * volume_score +
        signal_weights['momentum'] * momentum_score +
        signal_weights['rsi'] * rsi_score
    ).clip(-1, 1)

    # Position calculation based on confidence score
    position = confidence_score * MAX_LEVERAGE

    # Enhanced volatility regime adjustment using percentile-based approach
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_percentile = atr_pct.rolling(50).rank(pct=True)
    
    # Non-linear volatility scaling for smoother adjustments
    vol_scale = np.where(
        vol_percentile > 0.8,  # Top 20% volatility
        0.6 + 0.4 * (1 - (vol_percentile - 0.8) / 0.2),  # Scale from 0.6 to 1.0
        np.where(
            vol_percentile > 0.6,  # 60-80% volatility
            0.8 + 0.2 * (1 - (vol_percentile - 0.6) / 0.2),  # Scale from 0.8 to 1.0
            1.0  # Normal volatility
        )
    )
    
    position = position * vol_scale

    # Funding rate contrarian signals with improved filtering
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        
        # Dynamic thresholds based on recent funding volatility
        extreme_long = funding > (funding_ma + 1.5 * funding_std)
        extreme_short = funding < (funding_ma - 1.5 * funding_std)
        
        # Apply contrarian signals only during weak trends to avoid fighting strong moves
        weak_trend = ema_diff.abs() < (hysteresis_band * 1.2)
        
        # Reduce long positions when funding is extremely positive
        position[extreme_long & weak_trend & (position > 0)] *= 0.4
        # Add short positions when funding is extremely positive (contrarian)
        position[extreme_long & weak_trend & (position <= 0)] = -MAX_LEVERAGE * 0.6
        
        # Reduce short positions when funding is extremely negative
        position[extreme_short & weak_trend & (position < 0)] *= 0.4
        # Add long positions when funding is extremely negative (contrarian)
        position[extreme_short & weak_trend & (position >= 0)] = MAX_LEVERAGE * 0.6

    # Enhanced trend exhaustion protection using multiple indicators
    distance_from_ema = (close - ema_slow) / ema_slow
    overbought = distance_from_ema > exhaustion_threshold
    oversold = distance_from_ema < -exhaustion_threshold
    
    # Combine with RSI overbought/oversold for stronger exhaustion signals
    rsi_overbought = rsi > (100 - rsi_bounds[0])
    rsi_oversold = rsi < rsi_bounds[1]
    
    strong_overbought = overbought & rsi_overbought
    strong_oversold = oversold & rsi_oversold
    
    # Gradual position reduction for exhaustion
    position[strong_overbought & (position > 0)] *= 0.5
    position[strong_oversold & (position < 0)] *= 0.5
    position[overbought & ~strong_overbought & (position > 0)] *= 0.7
    position[oversold & ~strong_oversold & (position < 0)] *= 0.7

    # Forward fill neutral zones to prevent whipsaws
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # Ensure position stays within leverage limits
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