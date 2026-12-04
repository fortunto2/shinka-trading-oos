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

    # 1. CORE TREND: EMA crossover with enhanced hysteresis band
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    
    ema_diff = (ema_fast - ema_slow) / close
    hysteresis_band = 0.004  # Wider band for fewer trades
    
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)
    base_trend = pd.Series(0, index=close.index)
    base_trend[strong_bull] = 1
    base_trend[strong_bear] = -1

    # 2. VOLUME CONFIRMATION with adaptive threshold
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5  # 50% surge

    # 3. OBV MOMENTUM with divergence detection
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma
    
    # OBV divergence (10-period slope)
    obv_slope = (obv - obv.shift(10)) / 10
    price_slope = (close - close.shift(10)) / 10
    bullish_div = (price_slope < 0) & (obv_slope > 0)
    bearish_div = (price_slope > 0) & (obv_slope < 0)

    # 4. MOMENTUM CONFIRMATION (5-period returns + RSI)
    price_momentum = close.pct_change(5)
    rsi = vbt.RSI.run(close, window=14).rsi
    
    # PRIMARY POSITION MAPPING
    position = pd.Series(0.0, index=close.index)
    
    # A. STRONG SIGNALS: Trend + all confirmations
    strong_bullish = strong_bull & vol_surge & obv_rising & (price_momentum > 0) & (rsi > 50)
    strong_bearish = strong_bear & vol_surge & obv_falling & (price_momentum < 0) & (rsi < 50)
    position[strong_bullish] = MAX_LEVERAGE
    position[strong_bearish] = -MAX_LEVERAGE
    
    # B. MODERATE SIGNALS: Trend plus 2+ confirmations
    mod_bullish = strong_bull & ((vol_surge & obv_rising) | 
                                (vol_surge & (price_momentum>0)) | 
                                (obv_rising & (price_momentum>0)))
    mod_bearish = strong_bear & ((vol_surge & obv_falling) | 
                                (vol_surge & (price_momentum<0)) | 
                                (obv_falling & (price_momentum<0)))
    position[mod_bullish & ~strong_bullish] = MAX_LEVERAGE * 0.7  # 2.1x
    position[mod_bearish & ~strong_bearish] = -MAX_LEVERAGE * 0.7
    
    # C. WEAK SIGNALS: Base trend + at least 1 confirmation
    weak_bullish = strong_bull & (vol_surge | obv_rising | (price_momentum>0))
    weak_bearish = strong_bear & (vol_surge | obv_falling | (price_momentum<0))
    position[weak_bullish & (position == 0)] = MAX_LEVERAGE * 0.5  # 1.5x
    position[weak_bearish & (position == 0)] = -MAX_LEVERAGE * 0.5

    # D. DIVERGENCE SIGNALS (when not already positioned)
    position[bullish_div & (position <= 0)] = MAX_LEVERAGE * 0.5
    position[bearish_div & (position >= 0)] = -MAX_LEVERAGE * 0.5

    # NEUTRAL ZONE HANDLING - hold last position
    position[neutral_zone] = np.nan
    position = position.ffill().fillna(0)
    
    # VOLATILITY SCALING (30% leverage reduction)
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    vol_factor[vol_factor < 1] = 1  # Only scale down
    
    # Apply volatility scaling as temporary modifier
    position = position * (1/vol_factor.clip(1, 2)).values
    
    # FUNDING RATE CONTRARIAN
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        position.clip(-3, 3, inplace=True)  # Ensure proper clipping
        
        # Extreme funding - fade overleveraged positions
        overleveraged_long = funding > 0.00008
        overleveraged_short = funding < -0.00008
        
        # Reduce long exposure during overleveraged longs
        position[overleveraged_long & (position > 0)] *= 0.65
        position[overleveraged_short & (position < 0)] *= 0.65

    # CLIP AND RETURN
    position.clip(-MAX_LEVERAGE, MAX_LEVERAGE, inplace=True)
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