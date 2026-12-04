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
        hysteresis_band = 0.0035
        vol_surge_threshold = 1.6
        trend_strength_threshold = 0.0012
        volatility_adjustment = 0.85
        min_hold_periods = 10
    elif avg_price > 1000:  # ETH
        hysteresis_band = 0.0045
        vol_surge_threshold = 1.7
        trend_strength_threshold = 0.0015
        volatility_adjustment = 0.9
        min_hold_periods = 12
    else:  # SOL
        hysteresis_band = 0.006
        vol_surge_threshold = 1.9
        trend_strength_threshold = 0.002
        volatility_adjustment = 0.95
        min_hold_periods = 14

    # 2. Core trend indicators with adaptive lookback
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    ema_trend = close.ewm(span=50).mean()  # Primary trend filter
    
    # EMA difference normalized by price
    ema_diff = (ema_fast - ema_slow) / close
    ema_slope = (ema_fast - ema_fast.shift(3)) / 3 / close  # 3-period slope
    
    # 3. Volume confirmation with OBV divergence
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_threshold
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma
    
    # OBV divergence detection
    price_high = close.rolling(5).max()
    price_low = close.rolling(5).min()
    obv_high = obv.rolling(5).max()
    obv_low = obv.rolling(5).min()
    
    bullish_divergence = (close == price_low) & (obv > obv_low)
    bearish_divergence = (close == price_high) & (obv < obv_high)
    
    # 4. Momentum confirmation with RSI
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bullish = (rsi > 45) & (rsi < 70)  # Avoid overbought
    rsi_bearish = (rsi < 55) & (rsi > 30)  # Avoid oversold
    
    # 5. Volatility measurement
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # 6. Signal generation with multi-factor scoring
    position = pd.Series(0.0, index=df.index)
    
    # Bullish signals
    strong_bull = (
        (ema_diff > hysteresis_band) & 
        (ema_slope > trend_strength_threshold) &
        vol_surge & 
        obv_rising & 
        rsi_bullish
    )
    
    moderate_bull = (
        (ema_diff > hysteresis_band) & 
        (ema_slope > trend_strength_threshold) &
        (obv_rising | vol_surge) & 
        rsi_bullish
    )
    
    # Bearish signals
    strong_bear = (
        (ema_diff < -hysteresis_band) & 
        (ema_slope < -trend_strength_threshold) &
        vol_surge & 
        obv_falling & 
        rsi_bearish
    )
    
    moderate_bear = (
        (ema_diff < -hysteresis_band) & 
        (ema_slope < -trend_strength_threshold) &
        (obv_falling | vol_surge) & 
        rsi_bearish
    )
    
    # Divergence signals (override)
    position[bullish_divergence & (ema_fast > ema_slow)] = MAX_LEVERAGE * 0.8
    position[bearish_divergence & (ema_fast < ema_slow)] = -MAX_LEVERAGE * 0.8
    
    # Apply primary signals
    position[strong_bull] = MAX_LEVERAGE
    position[moderate_bull] = MAX_LEVERAGE * 0.7
    position[strong_bear] = -MAX_LEVERAGE
    position[moderate_bear] = -MAX_LEVERAGE * 0.7
    
    # 7. Volatility scaling
    vol_scale = 1.0 / np.sqrt(np.maximum(vol_factor, 0.5))
    position = position * vol_scale * volatility_adjustment
    
    # 8. Funding rate contrarian signals
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_extreme = (funding - funding_ma).abs() > 0.0001
        
        # Contrarian positioning when extreme and against current trend
        position[
            funding_extreme & 
            (funding > 0) & 
            (position > 0)
        ] *= 0.6  # Reduce long exposure
        
        position[
            funding_extreme & 
            (funding < 0) & 
            (position < 0)
        ] *= 0.6  # Reduce short exposure
        
        # Strong contrarian when extreme and neutral
        position[
            funding_extreme & 
            (funding > 0) & 
            (position.abs() < 0.5)
        ] = -MAX_LEVERAGE * 0.8
        
        position[
            funding_extreme & 
            (funding < 0) & 
            (position.abs() < 0.5)
        ] = MAX_LEVERAGE * 0.8
    
    # 9. Trend alignment for neutral positions
    primary_trend_bull = close > ema_trend
    primary_trend_bear = close < ema_trend
    
    position[(position.abs() < 0.5) & primary_trend_bull] = MAX_LEVERAGE * 0.4
    position[(position.abs() < 0.5) & primary_trend_bear] = -MAX_LEVERAGE * 0.4
    
    # 10. Minimum hold period enforcement
    position_changes = (position.diff().abs() > 0.1) & (position != 0)
    hold_counter = pd.Series(0, index=position.index)
    current_position = 0
    
    for i in range(len(position)):
        if hold_counter.iloc[i] > 0:
            hold_counter.iloc[i] = hold_counter.iloc[i] - 1
            position.iloc[i] = current_position
        elif position_changes.iloc[i]:
            current_position = position.iloc[i]
            hold_counter.iloc[i:] = min_hold_periods
    
    # Final leverage clamping
    return position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)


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