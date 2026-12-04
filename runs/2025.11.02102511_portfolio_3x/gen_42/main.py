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
    
    # Import vectorbt for indicators
    import vectorbt as vbt
    
    # Adaptive volatility scaling - replaces asset-specific hardcoding
    atr = vbt.ATR.run(high, low, close, window=14).atr
    volatility = atr / close
    volatility_factor = volatility.rolling(50).mean()
    
    # Unified dynamic thresholds (volatility-sensitive)
    hysteresis_band = 0.003 + (0.004 * (volatility_factor.clip(0.5, 3.0) - 0.5)/2.5
    vol_threshold = 1.5 + 0.5 * (volatility_factor.clip(0.8, 4.0) - 0.8)/3.2
    min_exhaustion = 0.08 + (0.12 * (volatility_factor.clip(0.7, 5.0) - 0.7)/4.3

    # Multi-timeframe trend convergence
    ema8 = close.ewm(span=8, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    
    trend_factor = (2 * (ema8 > ema21).astype(int) + 
                   (ema21 > ema50).astype(int) +
                   (ema50 < close).astype(int)) / 4.0
    
    # Momentum scoring - RSI based with divergence detection
    rsi = vbt.RSI.run(close, window=14).rsi
    momentum_score = pd.Series(0.0, index=close.index)
    momentum_score[rsi.between(45,70)] = 0.5  # Neutral zone
    
    # Enhanced momentum scoring using RSI divergence
    bull_div = (close.diff(3) < 0) & (rsi.diff(3) > 0)
    bear_div = (close.diff(3) > 0) & (rsi.diff(3) < 0)
    momentum_score[rsi < 35] = -1.0
    momentum_score[rsi > 65] = 1.0
    momentum_score[rsi < 30] = -1.5
    momentum_score[rsi > 70] = 1.5
    momentum_score[bull_div] = 2.0   # Bullish divergence
    momentum_score[bear_div] = -2.0  # Bearish divergence

    # Volume delta system with adaptive thresholds
    vol_ma = volume.rolling(20).mean()
    vol_delta = (volume - vol_ma) / vol_ma
    vol_score = vol_delta * vol_threshold  # Dynamic scaling
    
    # Position scoring framework (0-100 scale)
    position_score = pd.Series(50.0, index=close.index)
    
    # Apply dynamic weighting factors:
    # - Trend significance increases in low volatility (70% weight)
    # - Momentum gains importance when volatility >1.2x
    trend_weight = np.minimum(0.7, 0.7 * (1.0/volatility_factor))
    momentum_weight = 1.0 - trend_weight
    
    # Score assignment with hysteresis bands
    entry_buffer = hysteresis_band * 1.3
    glide_path = np.linspace(30, 70, num=21)  # Smooth transitions
    
    # Position scoring adjustments
    position_score += np.interp(trend_factor * trend_weight * 40, 
                              [0, 40], [10, 90]) - 50
    
    position_score += momentum_score * momentum_weight * 20
    
    position_score = position_score.clip(0, 100)
    
    # Adaptive position assignment
    position = pd.Series(0.0, index=close.index)
    
    # Core positions with hysteresis zones
    bull_zone = position_score > (65 + entry_buffer)
    bear_zone = position_score < (35 - entry_buffer)
    transition = (~bull_zone & ~bear_zone)
    
    # Volume-certified positions (enhanced leverage)
    position[bull_zone & (vol_score > 0.4)] = MAX_LEVERAGE
    position[bear_zone & (vol_score < -0.4)] = -MAX_LEVERAGE
    
    # Non-impulse positions (reduced leverage)
    position[bull_zone & (vol_score <= 0.4)] = MAX_LEVERAGE * 0.8
    position[bear_zone & (vol_score >= -0.4)] = -MAX_LEVERAGE * 0.8
    
    # Forward fill transition zones to avoid whipsaws
    position[transition] = np.nan
    position = position.fillna(method='ffill')
    
    # Volatility-targeted leverage scaling
    leverage_scale = np.minimum(1.0, 1.0 / volatility_factor**0.7)
    position *= leverage_scale
    
    # Profit compression catalysts
    profit_threshold = min_exhaustion * 1.3
    good_profit = (close.shift(5) * 1.08 < close) & (position > 0)
    bad_profit = (close.shift(5) * 0.92 > close) & (position < 0)
    
    position[good_profit] = position[good_profit] * 0.6
    position[bad_profit] = position[bad_profit] * 0.6
    
    # Final layer: Neutral position override
    position = position.fillna(0)
    position[(position.abs() < 0.1) & (trend_factor > 0.6)] = MAX_LEVERAGE * 0.4
    position[(position.abs() < 0.1) & (trend_factor < 0.4)] = -MAX_LEVERAGE * 0.4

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
