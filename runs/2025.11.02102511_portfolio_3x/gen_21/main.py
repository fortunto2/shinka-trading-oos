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
    Adaptive Confidence Scoring Strategy - Multi-Asset Always-In Portfolio.
    
    This strategy uses a dynamic confidence scoring system with asset-specific
    signal weighting to generate high-conviction entries while minimizing fees.
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # 1. Asset-specific parameter tuning
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        # BTC parameters (most liquid, needs stricter filters)
        signal_threshold = 65  # Higher threshold for BTC
        hysteresis_base = 0.003  # Base hysteresis band
        vol_surge_threshold = 1.5
        trend_strength_threshold = 1.9
        volatility_adjustment = 0.75
        min_hold_periods = 14
        funding_impact = 0.4
        obv_weight = 0.35  # OBV most important for BTC
        funding_weight = 0.15
        trend_weight = 0.30
        vol_weight = 0.20
    elif avg_price > 1000:  # ETH
        # ETH parameters
        signal_threshold = 60
        hysteresis_base = 0.004
        vol_surge_threshold = 1.6
        trend_strength_threshold = 1.8
        volatility_adjustment = 0.80
        min_hold_periods = 16
        funding_impact = 0.6
        obv_weight = 0.25
        funding_weight = 0.30  # Funding rate most important for ETH
        trend_weight = 0.25
        vol_weight = 0.20
    else:  # SOL
        # SOL parameters (most volatile)
        signal_threshold = 55
        hysteresis_base = 0.006
        vol_surge_threshold = 1.8
        trend_strength_threshold = 1.7
        volatility_adjustment = 0.85
        min_hold_periods = 18
        funding_impact = 0.3
        obv_weight = 0.20
        funding_weight = 0.20
        trend_weight = 0.30
        vol_weight = 0.30  # Volatility most important for SOL

    # 2. Market regime detection (trending vs mean-reverting)
    ema_50 = close.ewm(span=50).mean()
    adx = vbt.ADX.run(high, low, close, window=14).adx
    trend_strength = adx / 100  # Normalize to 0-1 range
    trending_market = trend_strength > 0.25
    
    # Adjust weights based on market regime
    if avg_price > 10000:  # BTC
        # In trending markets, emphasize trend signals more for BTC
        trend_weight *= (1 + trend_strength * 0.5)
        vol_weight *= (1 - trend_strength * 0.3)
    elif avg_price > 1000:  # ETH
        # For ETH, funding rate becomes more important in volatile markets
        funding_weight *= (1 + trend_strength * 0.4)
    else:  # SOL
        # For SOL, volume confirmation becomes more important in trending markets
        obv_weight *= (1 + trend_strength * 0.3)

    # 3. Core trend indicators with adaptive hysteresis
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    
    # Volatility-adjusted hysteresis band
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    hysteresis_band = hysteresis_base * np.sqrt(vol_factor)
    
    # EMA difference normalized by price
    ema_diff = (ema_fast - ema_slow) / close
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    
    # 4. Volume confirmation with volume profile analysis
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_threshold
    
    # Volume profile: detect volume concentration areas
    volume_ma = volume.rolling(10).mean()
    volume_std = volume.rolling(20).std()
    high_volume_nodes = volume > (volume_ma + 0.5 * volume_std)
    
    # OBV flow analysis
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma
    
    # 5. Funding rate analysis with predictive model
    funding_signal = pd.Series(0.0, index=df.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(48).std()
        
        # Extreme funding conditions
        extreme_long = funding > funding_ma + 0.5 * funding_std
        extreme_short = funding < funding_ma - 0.5 * funding_std
        
        # Funding rate momentum (predicts reversals)
        funding_momentum = funding.diff(3)
        
        # Contrarian signal: long when funding extremely negative and momentum turning positive
        funding_signal[extreme_short & (funding_momentum > 0)] = 1.0
        # Contrarian signal: short when funding extremely positive and momentum turning negative
        funding_signal[extreme_long & (funding_momentum < 0)] = -1.0
    
    # 6. Confidence scoring system (0-100)
    confidence_score = pd.Series(0.0, index=df.index)
    
    # Trend component (0-30 points)
    trend_score = pd.Series(0.0, index=df.index)
    trend_score[strong_bull] = 30.0 * trend_weight
    trend_score[strong_bear] = -30.0 * trend_weight
    
    # Volume component (0-20 points)
    vol_score = pd.Series(0.0, index=df.index)
    vol_score[vol_surge & high_volume_nodes & obv_rising] = 20.0 * vol_weight
    vol_score[vol_surge & high_volume_nodes & obv_falling] = -20.0 * vol_weight
    
    # Funding component (0-15 points)
    funding_score = funding_signal * 15.0 * funding_impact * funding_weight
    
    # OBV component (0-35 points)
    obv_score = pd.Series(0.0, index=df.index)
    obv_score[obv_rising] = 35.0 * obv_weight
    obv_score[obv_falling] = -35.0 * obv_weight
    
    # Combine all scores
    confidence_score = trend_score + vol_score + funding_score + obv_score
    
    # 7. Trend exhaustion filter
    distance_from_ema = (close - ema_slow) / ema_slow
    overbought = distance_from_ema > 0.12
    oversold = distance_from_ema < -0.12
    
    # Reduce confidence when overextended
    confidence_score[overbought & (confidence_score > 0)] *= 0.6
    confidence_score[oversold & (confidence_score < 0)] *= 0.6
    
    # 8. Position calculation based on confidence score
    position = pd.Series(0.0, index=df.index)
    
    # Map confidence score to position size (-3.0 to +3.0)
    max_confidence = 70.0  # Cap confidence to prevent overexposure
    position = confidence_score.clip(-max_confidence, max_confidence) * (MAX_LEVERAGE / max_confidence)
    
    # 9. Volatility scaling - more gradual adjustment
    vol_scale = 1.0 / np.sqrt(np.maximum(vol_factor, 0.5))
    position = position * vol_scale * volatility_adjustment
    
    # 10. Minimum hold filter with decay (reduces whipsaws)
    holding_state = pd.Series(0, index=df.index)
    current_position = 0
    hold_counter = 0
    
    for i in range(len(position)):
        if hold_counter > 0:
            # Continue holding previous position with gradual decay near end
            decay_factor = 1.0 - (hold_counter / min_hold_periods) * 0.3
            position.iloc[i] = current_position * decay_factor
            hold_counter -= 1
        else:
            # Check if we should initiate a new position
            if abs(position.iloc[i]) > 0.8:  # Only take meaningful positions
                current_position = position.iloc[i]
                hold_counter = min_hold_periods - 1
    
    # 11. Final neutral zone handling
    # If still neutral, align with primary trend but with reduced leverage
    trend_up = ema_fast > ema_slow
    position[(position == 0) & trend_up] = MAX_LEVERAGE * 0.3
    position[(position == 0) & ~trend_up] = -MAX_LEVERAGE * 0.3
    
    # Clip to leverage limits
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