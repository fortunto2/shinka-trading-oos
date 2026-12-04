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

    # 1. CORE TREND: EMA crossover with consistent hysteresis
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    
    # EMA difference normalized by price
    ema_diff = (ema_fast - ema_slow) / close
    
    # Wider hysteresis band (0.5%) to reduce trade frequency
    hysteresis_band = 0.005
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)
    
    # 2. VOLUME CONFIRMATION: Stricter requirements
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.8  # Higher threshold for real breakouts
    
    # OBV confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma
    
    # 3. MINIMUM HOLD PERIOD FILTER (CRITICAL FOR FEE EFFICIENCY)
    min_hold_periods = 12  # 12 hours minimum hold
    
    # Strong signals require all confirmations
    strong_bullish_signal = strong_bull & vol_surge & obv_rising
    strong_bearish_signal = strong_bear & vol_surge & obv_falling
    
    # Apply minimum hold period using rolling window
    position = pd.Series(0.0, index=df.index)
    position[strong_bullish_signal] = MAX_LEVERAGE
    position[strong_bearish_signal] = -MAX_LEVERAGE
    
    # Forward fill during minimum hold period
    for i in range(1, len(position)):
        if position.iloc[i] != 0:
            # Start new hold period
            for j in range(1, min_hold_periods):
                if i + j < len(position):
                    position.iloc[i + j] = position.iloc[i]
    
    # 4. FUNDING RATE CONTRARIAN (only in neutral zone)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        
        # Dynamic thresholds based on standard deviation
        extreme_long = funding > (funding_ma + 2 * funding_std)
        extreme_short = funding < (funding_ma - 2 * funding_std)
        
        # Only apply contrarian signals when in neutral zone
        position[neutral_zone & extreme_long] = -MAX_LEVERAGE * 0.7
        position[neutral_zone & extreme_short] = MAX_LEVERAGE * 0.7
    
    # 5. VOLATILITY SCALING (smooth adjustment)
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # Smooth scaling using square root for gradual adjustment
    vol_scale = 1.0 / np.sqrt(np.maximum(vol_factor, 0.5))
    position = position * vol_scale
    
    # 6. TREND EXHAUSTION FILTER
    distance_from_ema = (close - ema_slow) / ema_slow
    overbought = distance_from_ema > 0.15  # 15% threshold
    oversold = distance_from_ema < -0.15  # 15% threshold
    
    # Reduce position size when exhausted
    position[overbought & (position > 0)] *= 0.7
    position[oversold & (position < 0)] *= 0.7
    
    # 7. CRITICAL: HOLD PREVIOUS POSITION IN NEUTRAL ZONE
    # This prevents flip-flopping and reduces trade frequency
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill')
    
    # Fill any remaining NaNs (beginning of series)
    position = position.fillna(0)
    
    # 8. DEFAULT POSITION FOR REMAINING NEUTRAL (AGGRESSIVE TREND FOLLOWING)
    trend_up = ema_fast > ema_slow
    position[(position == 0) & trend_up] = MAX_LEVERAGE * 0.5
    position[(position == 0) & ~trend_up] = -MAX_LEVERAGE * 0.5
    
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