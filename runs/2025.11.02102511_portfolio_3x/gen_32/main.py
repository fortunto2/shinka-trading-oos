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
    Enhanced Gen 6 Strategy with Asset-Specific Optimization
    
    Key Improvements:
    1. Asset-specific parameters for hysteresis, volume, and volatility
    2. Multi-indicator confirmation (EMA, OBV, RSI, MACD)
    3. Gradual volatility scaling using sqrt(1/vol_factor)
    4. Dynamic hold periods based on volatility regimes
    5. Position scoring system (0-5) for nuanced leverage allocation
    6. Enhanced funding rate signals with trend strength filters
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # Asset-specific parameter tuning
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        hysteresis_band = 0.0035  # Wider band to reduce trades
        vol_surge_threshold = 1.6  # Lower volume requirement
        min_hold_base = 10         # Base hold period
        exhaustion_threshold = 0.12
        funding_threshold = 0.0001
    elif avg_price > 1000:  # ETH
        hysteresis_band = 0.0045
        vol_surge_threshold = 1.7
        min_hold_base = 12
        exhaustion_threshold = 0.13
        funding_threshold = 0.00012
    else:  # SOL
        hysteresis_band = 0.006
        vol_surge_threshold = 1.9
        min_hold_base = 16
        exhaustion_threshold = 0.16
        funding_threshold = 0.00015

    # 1. Core Trend Indicators
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    ema_diff = (ema_fast - ema_slow) / close
    
    # 2. Volume Confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_threshold
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    
    # 3. Momentum Indicators
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bullish = rsi > 50
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_bullish = macd.hist > 0
    
    # 4. Volatility Measurement
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # 5. Position Scoring System (0-5 points)
    score = pd.Series(0, index=df.index)
    
    # Base points for EMA crossover
    score[ema_diff > hysteresis_band] += 2
    score[ema_diff < -hysteresis_band] += 2
    
    # Confirmation points
    score[(ema_diff > 0) & vol_surge & obv_rising] += 1
    score[(ema_diff < 0) & vol_surge & (~obv_rising)] += 1
    score[(ema_diff > 0) & rsi_bullish] += 1
    score[(ema_diff < 0) & (~rsi_bullish)] += 1
    score[(ema_diff > 0) & macd_bullish] += 1
    score[(ema_diff < 0) & (~macd_bullish)] += 1
    
    # 6. Position Mapping
    position = pd.Series(0.0, index=df.index)
    
    # Bullish positions
    position[score >= 4] = MAX_LEVERAGE          # Strong conviction
    position[score == 3] = MAX_LEVERAGE * 0.7    # Moderate conviction
    position[score == 2] = MAX_LEVERAGE * 0.4    # Weak conviction
    
    # Bearish positions
    position[score <= -4] = -MAX_LEVERAGE
    position[score == -3] = -MAX_LEVERAGE * 0.7
    position[score == -2] = -MAX_LEVERAGE * 0.4
    
    # 7. Volatility Scaling
    vol_scale = 1.0 / np.sqrt(np.maximum(vol_factor, 0.5))
    position = position * vol_scale
    
    # 8. Dynamic Hold Periods
    vol_regime = np.select(
        [vol_factor < 0.8, vol_factor > 1.5],
        [min_hold_base * 0.8, min_hold_base * 1.5],
        default=min_hold_base
    )
    
    # 9. Funding Rate Contrarian
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        extreme_long = funding > funding_threshold
        extreme_short = funding < -funding_threshold
        
        # Only act when trend is weak (|score| < 3)
        weak_trend = score.abs() < 3
        position[extreme_long & weak_trend] = -MAX_LEVERAGE * 0.8
        position[extreme_short & weak_trend] = MAX_LEVERAGE * 0.8
    
    # 10. Trend Exhaustion
    distance = (close - ema_slow) / ema_slow
    overbought = distance > exhaustion_threshold
    oversold = distance < -exhaustion_threshold
    position[overbought & (position > 0)] *= 0.6
    position[oversold & (position < 0)] *= 0.6
    
    # 11. Default Position
    neutral = position == 0
    position[neutral & (ema_fast > ema_slow)] = MAX_LEVERAGE * 0.3
    position[neutral & (ema_fast < ema_slow)] = -MAX_LEVERAGE * 0.3
    
    # 12. Hold Period Enforcement
    position_changes = position.diff().abs() > 0.1
    hold_counter = 0
    current_position = 0
    
    for i in range(len(position)):
        if hold_counter > 0:
            hold_counter -= 1
            position.iloc[i] = current_position
        elif position_changes.iloc[i]:
            current_position = position.iloc[i]
            hold_counter = int(vol_regime.iloc[i])
    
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