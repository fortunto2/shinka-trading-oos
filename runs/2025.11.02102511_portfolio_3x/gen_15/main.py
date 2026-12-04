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

    # 1. CORE TREND: EMA crossover with enhanced hysteresis
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    
    # Wider hysteresis band to reduce whipsaws
    ema_diff = (ema_fast - ema_slow) / close
    hysteresis_band = 0.004  # 0.4% band
    
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # 2. VOLUME CONFIRMATION: Surge detection
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5  # 50% above average

    # 3. OBV: Enhanced volume flow confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma
    
    # OBV momentum for stronger confirmation
    obv_slope = obv.diff(5)
    obv_momentum_bull = obv_slope > 0
    obv_momentum_bear = obv_slope < 0
    obv_confirmed_bull = obv_rising & obv_momentum_bull
    obv_confirmed_bear = obv_falling & obv_momentum_bear

    # 4. PRICE MOMENTUM: 5-period returns
    price_momentum = close.pct_change(5)
    price_momentum_bull = price_momentum > 0
    price_momentum_bear = price_momentum < 0

    # 5. DIVERGENCE DETECTION
    price_slope = (close - close.shift(10)) / 10
    bullish_div = (price_slope < 0) & (obv_slope > 0)
    bearish_div = (price_slope > 0) & (obv_slope < 0)

    # POSITION LOGIC: Multi-tier confirmation system
    position = pd.Series(0.0, index=close.index)
    
    # STRONG SIGNALS: All 4 confirmations align
    strong_bullish = strong_bull & vol_surge & obv_confirmed_bull & price_momentum_bull
    strong_bearish = strong_bear & vol_surge & obv_confirmed_bear & price_momentum_bear
    position[strong_bullish] = MAX_LEVERAGE
    position[strong_bearish] = -MAX_LEVERAGE
    
    # MODERATE SIGNALS: Trend + 2-3 confirmations
    mod_bullish = strong_bull & ((vol_surge & obv_confirmed_bull) | 
                                (vol_surge & price_momentum_bull) | 
                                (obv_confirmed_bull & price_momentum_bull))
    mod_bearish = strong_bear & ((vol_surge & obv_confirmed_bear) | 
                                (vol_surge & price_momentum_bear) | 
                                (obv_confirmed_bear & price_momentum_bear))
    position[mod_bullish & ~strong_bullish] = MAX_LEVERAGE * 0.7  # 2.1x
    position[mod_bearish & ~strong_bearish] = -MAX_LEVERAGE * 0.7
    
    # WEAK SIGNALS: Base trend + at least 1 confirmation
    weak_bullish = strong_bull & (vol_surge | obv_confirmed_bull | price_momentum_bull)
    weak_bearish = strong_bear & (vol_surge | obv_confirmed_bear | price_momentum_bear)
    position[weak_bullish & (position == 0)] = MAX_LEVERAGE * 0.5  # 1.5x
    position[weak_bearish & (position == 0)] = -MAX_LEVERAGE * 0.5

    # DIVERGENCE SIGNALS: Hidden accumulation/distribution
    position[bullish_div & (position <= 0)] = MAX_LEVERAGE * 0.5
    position[bearish_div & (position >= 0)] = -MAX_LEVERAGE * 0.5

    # NEUTRAL ZONE: Hold last position (critical for fee efficiency)
    position[neutral_zone] = np.nan
    position = position.ffill().fillna(0)
    
    # VOLATILITY SCALING: 30% leverage reduction
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    high_vol = vol_factor > 1.5
    position[high_vol] = position[high_vol] * 0.7
    
    # FUNDING RATE CONTRARIAN
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        extreme_long = funding > 0.0001  # Overleveraged longs
        extreme_short = funding < -0.0001  # Overleveraged shorts
        
        # Moderate contrarian adjustments
        position[extreme_long & (position > 0)] *= 0.5  # Reduce longs
        position[extreme_short & (position < 0)] *= 0.5  # Reduce shorts

    # TREND EXHAUSTION: 10% from EMA
    distance_from_ema = (close - ema_slow) / ema_slow
    overbought = distance_from_ema > 0.1
    oversold = distance_from_ema < -0.1
    position[overbought & (position > 0)] *= 0.7
    position[oversold & (position < 0)] *= 0.7

    # FINAL CLIPPING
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