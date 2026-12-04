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
    """
    Calculate Unified Momentum-Beta position signal.

    Core innovations:
    1. Momentum Stacking Thresholds - Indicators provide discrete votes
    2. Keltner Channel Volume Breakouts - Reduces false signals
    3. All-Volatility Hysteresis System - Dynamic penalty zones
    4. Position Frameworks - Replaces blended signals with rule tables
    5. Beta Scaling - Auto-adjust SOL exposure to volatility
    
    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # ======== VOLATILITY PROFILE ========
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()
    
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03
    
    # ======== MAIN SYSTEM PARAMS ========
    # Beta scaling factor for SOL-high vol penalty
    beta_scale = 0.7 if is_sol else 1.0
    
    # Momentum stacks reporting binary currents
    momentum_modules = {
        'divergence': {'btc_weight': 0.8, 'eth_weight': 0.9, 'sol_weight': 0.7},
        'trend_state': {'btc_weight': 1.0, 'eth_weight': 1.1, 'sol_weight': 1.0},
        'vol_break': {'btc_weight': 0.6, 'eth_weight': 0.8, 'sol_weight': 0.9}
    }
    
    # All-volatility hysteresis
    base_hyst = 0.45 if is_btc else (0.35 if is_eth else 0.3)
    min_hold = 14 if is_btc else (12 if is_eth else 10)
    
    # ======== INDICATOR SYSTEMS ========
    # Keltner Channels with volume breakouts
    ema_20 = close.ewm(span=20).mean()
    atr_10 = vbt.ATR.run(high, low, close, window=10).atr
    keltner_upper = ema_20 + atr_10 * 1.5
    keltner_lower = ema_20 - atr_10 * 1.5
    vol_ma = volume.rolling(20).mean()
    vol_break_up = (close > keltner_upper) & (volume > vol_ma * 1.5)
    vol_break_down = (close < keltner_lower) & (volume > vol_ma * 1.5)
    
    # Momentum divergence system (discrete votes)
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.ewm(span=20).mean()
    price_ma = close.ewm(span=20).mean()
    bull_div = (obv > obv_ma) & (close < price_ma)
    bear_div = (obv < obv_ma) & (close > price_ma)
    
    # Trend & Funding System
    macd = vbt.MACD.run(close, 12, 26, 9)
    bull_trend = macd.hist > 0
    bear_trend = macd.hist < 0
    funding_extreme = funding_rate.abs() > funding_rate.rolling(24).mean() + 2*funding_rate.rolling(24).std()
    bull_fund = (funding_rate < 0) & funding_extreme
    bear_fund = (funding_rate > 0) & funding_extreme
    
    # ======== MOMENTUM STACKING ========
    momentum_strength = pd.Series(0, index=close.index)
    
    # Apply binary votes with asset weights
    for condition, weight_map in momentum_modules.items():
        weight = weight_map['btc_weight'] if is_btc else (
            weight_map['eth_weight'] if is_eth else weight_map['sol_weight']
        )
        
        if condition == 'divergence':
            momentum_strength[bull_div] += weight
            momentum_strength[bear_div] -= weight
        elif condition == 'trend_state':
            momentum_strength[bull_trend] += weight
            momentum_strength[bear_trend] -= weight
            momentum_strength[bull_fund] += weight * 0.5
            momentum_strength[bear_fund] -= weight * 0.5
        elif condition == 'vol_break':
            momentum_strength[vol_break_up] += weight
            momentum_strength[vol_break_down] -= weight
    
    # ======== UNIFIED POSITION FRAMEWORK ========
    pos_table = pd.Series(0, index=close.index)
    
    # Position Assignment Rules
    bull_3x = (
        (momentum_strength > 2.5) | 
        (vol_break_up & bull_trend)
    )
    bull_2x = (
        (momentum_strength > 1.8) | 
        (bull_div & bull_trend)
    )
    bull_1x = (momentum_strength > 0.5)
    
    bear_3x = (
        (momentum_strength < -2.5) | 
        (vol_break_down & bear_trend)
    )
    bear_2x = (
        (momentum_strength < -1.8) | 
        (bear_div & bear_trend)
    )
    bear_1x = (momentum_strength < -0.5)
    
    pos_table[bull_3x] = 3.0
    pos_table[bull_2x] = 2.0
    pos_table[bull_1x] = 1.0
    pos_table[bear_3x] = -3.0
    pos_table[bear_2x] = -2.0
    pos_table[bear_1x] = -1.0
    
    # ======== VOL-RESPONSIVE PENALTY SYSTEM ========
    # All-volatility dynamic hysteresis
    vol_factor = atr_pct / atr_pct.rolling(50).median().replace(0, np.nan).fillna(method='bfill')
    band_width = base_hyst * vol_factor.clip(0.7, 1.5)
    band_signal = momentum_strength.abs()
    
    # Position decay during adverse moves
    pos_decay = pd.Series(1.0, index=close.index)
    
    # Hysteresis penalty zones
    in_penalty_zone = (
        (pos_table > 0) & (band_signal < band_width) |
        (pos_table < 0) & (band_signal < band_width)
    )
    pos_decay[in_penalty_zone] = 0.7
    
    # With penalty during volatility expansion
    vol_expansion = vol_factor > 1.3
    pos_decay[in_penalty_zone & vol_expansion] = 0.5
    
    # ======== VOL-PROTECTED POSITION ========
    final_position = pos_table * pos_decay
    
    # Boost trend-aligned moves
    trend_boost = pd.Series(1.0, index=close.index)
    trend_boost[bull_trend & (final_position > 0)] = 1.3
    trend_boost[bear_trend & (final_position < 0)] = 1.3
    final_position = final_position * trend_boost
    
    # SOL-SPECIFIC VOLTAILITY CAP
    if is_sol:
        vol_percentile = atr_pct.rolling(50).apply(lambda x: x.rank(pct=True).iloc[-1])
        # Conditional beta scaling in high vol (60% penalty at VIX-like conditions)
        vol_penalty = 1 - (vol_percentile * 0.5)
        final_position = final_position * vol_penalty.clip(0.4, 1.0)
    
    # Minimum Holding Period Enforcement
    pos_changed = final_position.diff().abs() > 0.2
    hold_mask = pos_changed.rolling(min_hold).sum() > 0
    final_position = final_position.where(hold_mask, final_position.shift(1))
    
    # Final Overvoltage Check
    return final_position.clip(-3.0, 3.0)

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

        # Calculate position targets
        position_target = calculate_simple_signals(df)

        # Capital allocation for this asset
        weight = CAPITAL_ALLOCATION[asset_name]
        init_cash = 10000.0 * weight

        # Create orders DataFrame: target position at each bar
        # Use TargetPercent to maintain continuous position
        orders = position_target / MAX_LEVERAGE  # Convert to percentage (e.g., 3.0 → 1.0 = 100%)

        # Run backtest
        portfolio = vbt.Portfolio.from_orders(
            close=df['close'],
            size=orders,
            size_type='targetpercent',
            fees=0.0002,  # 0.02% maker fees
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