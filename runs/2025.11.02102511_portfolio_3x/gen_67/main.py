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

    # Asset-specific parameter tuning with SOL focus
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        hysteresis_band = 0.005
        min_hold_periods = 14
        vol_surge_threshold = 1.6
        exhaustion_threshold = 0.20
    elif avg_price > 1000:  # ETH
        hysteresis_band = 0.006
        min_hold_periods = 16
        vol_surge_threshold = 1.7
        exhaustion_threshold = 0.14
    else:  # SOL - WIDER HYSTERESIS & STRONGER VOLUME CONFIRMATION
        hysteresis_band = 0.012  # Increased from 0.008 to reduce whipsaws
        min_hold_periods = 14    # Reduced from 18 for quicker exits
        vol_surge_threshold = 2.2 # Stronger volume requirement
        exhaustion_threshold = 0.25 # Larger move tolerance

    # Core trend indicators - EMA crossover (8/21)
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    
    # EMA difference with hysteresis bands
    ema_diff = (ema_fast - ema_slow) / close
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)
    
    # Enhanced Volume Confirmation System =======================================
    vol_ma = volume.rolling(20).mean()
    # Volume surge with triple confirmation
    vol_surge = (volume > vol_ma * vol_surge_threshold) & \
                (volume > volume.rolling(5).mean() * 1.3) & \
                (volume > volume.shift(1) * 1.5)
    
    # OBV momentum with acceleration filter
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = (obv > obv_ma) & (obv.diff(3) > 0)
    obv_falling = (obv < obv_ma) & (obv.diff(3) < 0)
    # ========================================================================
    
    # Position calculation with multi-signal confirmation
    position = pd.Series(0.0, index=df.index)
    
    # STRONG SIGNALS (3+ confirmations) ======================================
    strong_bullish_signal = strong_bull & vol_surge & obv_rising
    strong_bearish_signal = strong_bear & vol_surge & obv_falling
    
    # Apply with immediate execution (no rolling filter)
    position[strong_bullish_signal] = MAX_LEVERAGE
    position[strong_bearish_signal] = -MAX_LEVERAGE
    
    # MODERATE SIGNALS (2 confirmations) =====================================
    moderate_bullish = strong_bull & (vol_surge | obv_rising)
    moderate_bearish = strong_bear & (vol_surge | obv_falling)
    
    position[moderate_bullish & (position == 0)] = MAX_LEVERAGE * 0.7
    position[moderate_bearish & (position == 0)] = -MAX_LEVERAGE * 0.7
    
    # Hold positions through neutral zones
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)
    
    # Enhanced Market-Wide Crash Detection ===================================
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Volatility-adjusted thresholds
        funding_vol = funding.rolling(24).std()
        extreme_long = funding > (0.0001 + funding_vol*3)
        extreme_short = funding < (-0.0001 - funding_vol*3)
        
        # Market panic signal: high vol + extreme funding + price drop
        atr = vbt.ATR.run(high, low, close, window=14).atr
        atr_pct = atr / close
        high_vol = atr_pct > atr_pct.rolling(50).quantile(0.85)
        price_drop = close < close.rolling(12).min()
        
        panic_signal = high_vol & (extreme_long | extreme_short) & price_drop
        
        # Aggressive short positioning during confirmed panic
        position[panic_signal] = -MAX_LEVERAGE * 0.9
    
    # Precision Volatility Scaling ===========================================
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # Non-linear scaling: sqrt reduces extreme volatility impact
    vol_scale = np.minimum(1.0, 1 / np.sqrt(np.maximum(vol_factor, 0.6)))
    position = position * vol_scale
    
    # Trend Exhaustion Protection ============================================
    distance_from_ema = (close - ema_slow) / ema_slow
    overbought = distance_from_ema > exhaustion_threshold
    oversold = distance_from_ema < -exhaustion_threshold
    
    position[overbought & (position > 0)] *= 0.7
    position[oversold & (position < 0)] *= 0.7
    
    # Adaptive Holding Periods ===============================================
    # Longer holds for BTC/ETH, quicker exits for SOL
    hold_periods = min_hold_periods if avg_price > 1000 else min_hold_periods - 4
    current_position = 0
    hold_counter = 0
    position_final = pd.Series(0.0, index=close.index)
    
    for i in range(len(position)):
        if hold_counter > 0:
            position_final.iloc[i] = current_position
            hold_counter -= 1
        else:
            if abs(position.iloc[i] - current_position) > 0.8:  # Significant change
                current_position = position.iloc[i]
                hold_counter = hold_periods - 1
            position_final.iloc[i] = current_position
    
    # Default Trend Following ================================================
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