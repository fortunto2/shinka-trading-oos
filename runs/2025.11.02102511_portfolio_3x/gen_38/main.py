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
    
    # Asset-specific optimization
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        hyst_band = 0.005
        vol_surge_thresh = 1.7
        exhaustion_thresh = 0.13
        min_hold = 12
        volatility_adj = 0.85
    elif avg_price > 1000:  # ETH
        hyst_band = 0.006
        vol_surge_thresh = 1.8
        exhaustion_thresh = 0.14
        min_hold = 14
        volatility_adj = 0.8
    else:  # SOL
        hyst_band = 0.008
        vol_surge_thresh = 2.0
        exhaustion_thresh = 0.18
        min_hold = 15
        volatility_adj = 0.75

    # Core trend indicators - weight EMA(8) 60%, EMA(21) 40%
    ema8 = close.ewm(span=8).mean()
    ema21 = close.ewm(span=21).mean()
    ema_diff = (ema8 - ema21) / close
    
    # Momentum scoring: weight near-term momentum higher
    mom_score = 0.6 * close.pct_change(3).clip(-0.05,0.05) + \
               0.4 * close.pct_change(8).clip(-0.05,0.05)
    
    # Volume confirmation system
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_thresh
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = (obv > obv_ma) & (obv.diff() > 0)
    
    # Position scoring based on multi-factor confidence
    bull_score = pd.Series(0.0, index=close.index)
    bear_score = pd.Series(0.0, index=close.index)
    
    # Base trend (40% weight)
    bull_score += ema_diff * 40 / hyst_band
    bear_score -= ema_diff * 40 / hyst_band
    
    # Volume/OBV (30% weight)
    bull_score += (vol_surge & obv_rising) * 30
    bear_score += (vol_surge & ~obv_rising) * 30
    
    # Momentum (30% weight)
    bull_score += mom_score * 3000
    bear_score -= mom_score * 3000
    
    # Normalize and apply hysteresis zones
    bull_zone = bull_score > 50
    bear_zone = bear_score > 50
    neutral_zone = ~(bull_zone | bear_zone)
    
    # Position determination with volume-based leverage
    position = pd.Series(0.0, index=close.index)
    
    # Volume-certified positions get max leverage (3x)
    position[bull_zone & vol_surge] = MAX_LEVERAGE
    position[bear_zone & vol_surge] = -MAX_LEVERAGE
    
    # Volume-deficient positions get reduced leverage
    position[bull_zone & ~vol_surge] = MAX_LEVERAGE * 0.7
    position[bear_zone & ~vol_surge] = -MAX_LEVERAGE * 0.7
    
    # Hold positions through neutral zones
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)
    
    # Funding-based contra-trend positions (only during weak trend phases)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_upper = funding.rolling(8).mean() * (1.3 if avg_price <1000 else 1.1)
        funding_lower = funding_upper * -1
        
        contra_bull = funding > funding_upper
        contra_bear = funding < funding_lower
        
        position[contra_bull & (position > 0)] *= 0.5
        position[contra_bull & (position <=0)] = -MAX_LEVERAGE * volatility_adj
        
        position[contra_bear & (position <0)] *= 0.5
        position[contra_bear & (position >=0)] = MAX_LEVERAGE * volatility_adj
    
    # Volatility-dependent leverage scaling
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct.rolling(50).mean()
    
    # Smooth scaling (sqrt diminishes effect of extreme volatility)
    vol_scale = np.minimum(1.0, 1 / np.sqrt(np.maximum(vol_factor, 0.5)))
    position = position * vol_scale * volatility_adj
    
    # Trend exhaustion detection (pre-crash protection)
    ema_distance = (close - ema21) / ema21
    overextended_long = ema_distance > exhaustion_thresh
    overextended_short = ema_distance < -exhaustion_thresh
    position[overextended_long & (position > 0)] *= 0.65
    position[overextended_short & (position < 0)] *= 0.65
    
    # Min holding period enforcement
    hold_counter = min_hold
    current_position = 0
    position_final = pd.Series(0.0, index=close.index)
    
    for i in range(len(position)):
        if hold_counter > 0:
            position_final.iloc[i] = current_position
            hold_counter -= 1
        else:
            # Conditional: only change if position exceeds leverage threshold
            if abs(position.iloc[i]) > 1.0 and not neutral_zone.iloc[i]:
                current_position = position.iloc[i]
                hold_counter = min_hold - 1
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
