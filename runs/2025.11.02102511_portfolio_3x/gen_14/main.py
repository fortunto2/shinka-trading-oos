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

# Asset-specific parameters based on volatility profile
ASSET_PARAMS = {
    'BTC': {
        'hysteresis_band': 0.005,  # 0.5% band (less volatile)
        'vol_threshold': 1.4,
        'min_hold_hours': 18,
        'trend_strength_threshold': 0.01
    },
    'ETH': {
        'hysteresis_band': 0.006,  # 0.6% band
        'vol_threshold': 1.5,
        'min_hold_hours': 16,
        'trend_strength_threshold': 0.012
    },
    'SOL': {
        'hysteresis_band': 0.008,  # 0.8% band (more volatile)
        'vol_threshold': 1.7,
        'min_hold_hours': 12,
        'trend_strength_threshold': 0.015
    }
}


def calculate_simple_signals(df: pd.DataFrame) -> pd.Series:
    """
    VOLATILITY-ADAPTIVE HYSTERESIS STRATEGY - Multi-Asset Always-In Portfolio.

     CORE INNOVATIONS:
    1. Asset-specific hysteresis bands (BTC: 0.5%, ETH: 0.6%, SOL: 0.8%)
    2. Minimum holding period filter (12-18 hours) to reduce churn
    3. Volatility-weighted confidence scoring (0-1.0) for position sizing
    4. Funding rate as primary contrarian signal (not secondary)
    5. Adaptive volume thresholds based on current volatility regime

     TARGETED IMPROVEMENTS OVER CURRENT PROGRAM:
    - Current: Calmar 0.06, APR 1.43%, too many trades
    - Target: Calmar > 6.0, APR > 100%, fewer than 500 trades

    STRATEGY PRINCIPLES:
    - Wider hysteresis bands to prevent whipsaws (critical for fee efficiency)
    - Minimum holding period ensures trades last long enough to be profitable
    - Position sizing scales with signal confidence and market volatility
    - Funding rate extremes trigger aggressive contrarian positioning
    - Volume confirmation adapts to current market conditions

    Args:
        df: DataFrame with OHLCV + funding_rate data

    Returns:
        Series with position targets from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    # Extract asset name from dataframe index or column
    asset_name = 'BTC'  # Default
    if isinstance(df.index, pd.MultiIndex):
        asset_name = df.index.get_level_values('symbol').unique()[0]
    elif 'symbol' in df.columns:
        asset_name = df['symbol'].iloc[0]
    
    # Get asset-specific parameters
    params = ASSET_PARAMS.get(asset_name, ASSET_PARAMS['BTC'])

    # Import VectorBT for indicators
    import vectorbt as vbt

    # 1. CORE TREND: EMA crossover with asset-specific hysteresis
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    
    # Calculate EMA difference as percentage of price
    ema_diff = (ema_fast - ema_slow) / close
    hysteresis_band = params['hysteresis_band']

    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # 2. VOLATILITY MEASUREMENT: ATR-based regime detection
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # High volatility regime (for adaptive thresholds)
    high_vol = vol_factor > 1.3
    
    # 3. VOLUME ANALYSIS: Adaptive surge detection based on volatility
    vol_ma = volume.rolling(20).mean()
    # Wider volume thresholds in high volatility regimes
    vol_threshold = params['vol_threshold'] * (1.0 + 0.3 * high_vol.astype(int))
    vol_surge = volume > vol_ma * vol_threshold

    # 4. OBV: Volume flow confirmation with momentum
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma
    
    # OBV momentum (5-period change)
    obv_slope = obv.diff(5)
    obv_momentum_bull = obv_slope > 0
    obv_momentum_bear = obv_slope < 0

    # 5. FUNDING RATE: Primary contrarian signal (not secondary)
    funding_extreme = False
    funding_strength = 0.0
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Detect extreme funding conditions
        extreme_long = funding > 0.00012
        extreme_short = funding < -0.00012
        
        # Calculate funding strength (how extreme it is)
        funding_strength = np.where(
            extreme_long, 
            np.minimum(1.0, (funding - 0.00012) / 0.00005),
            np.where(
                extreme_short,
                -np.minimum(1.0, (-funding - 0.00012) / 0.00005),
                0.0
            )
        )
        
        funding_extreme = extreme_long | extreme_short

    # 6. TREND STRENGTH: Measure how strong the trend is
    trend_strength = np.abs(ema_diff) / params['trend_strength_threshold']
    trend_strength = np.minimum(1.0, trend_strength)  # Cap at 1.0

    # 7. CONFIDENCE SCORING SYSTEM (0.0 to 1.0)
    # Base confidence from trend strength
    confidence = trend_strength
    
    # Add volume confirmation (only if not in extreme funding)
    volume_confidence = np.where(
        vol_surge, 
        0.3, 
        np.where(
            vol_surge & high_vol, 
            0.2, 
            0.0
        )
    )
    confidence = np.minimum(1.0, confidence + volume_confidence)
    
    # Add OBV confirmation
    obv_confidence = np.where(
        obv_rising & obv_momentum_bull, 
        0.2, 
        np.where(
            obv_falling & obv_momentum_bear, 
            0.2, 
            0.0
        )
    )
    confidence = np.minimum(1.0, confidence + obv_confidence)
    
    # 8. BASE POSITION CALCULATION
    base_position = pd.Series(0.0, index=df.index)
    base_position[strong_bull] = MAX_LEVERAGE
    base_position[strong_bear] = -MAX_LEVERAGE
    base_position[neutral_zone] = np.nan
    base_position = base_position.fillna(method='ffill').fillna(0)

    # 9. APPLY CONFIDENCE SCALING TO POSITION
    position = base_position * confidence
    
    # 10. FUNDING RATE CONTRARIAN OVERRIDES (AGGRESSIVE)
    if funding_extreme:
        # When funding is extremely positive, fade the longs
        position = np.where(
            (funding_strength > 0.5) & (position > 0),
            -MAX_LEVERAGE * 0.8,
            position
        )
        
        # When funding is extremely negative, fade the shorts
        position = np.where(
            (funding_strength < -0.5) & (position < 0),
            MAX_LEVERAGE * 0.8,
            position
        )
        
        # When funding is extremely positive but price is falling, go short
        position = np.where(
            (funding_strength > 0.7) & (ema_diff < 0),
            -MAX_LEVERAGE,
            position
        )
        
        # When funding is extremely negative but price is rising, go long
        position = np.where(
            (funding_strength < -0.7) & (ema_diff > 0),
            MAX_LEVERAGE,
            position
        )
    
    # Convert to Series
    position = pd.Series(position, index=df.index)
    
    # 11. VOLATILITY SCALING (MORE AGGRESSIVE)
    position[high_vol] = position[high_vol] * 0.6  # 40% reduction
    
    # 12. MINIMUM HOLDING PERIOD FILTER (CRITICAL FOR FEE EFFICIENCY)
    # Track when positions change significantly
    position_change = position.diff().abs() > 0.5
    
    # Create a counter for how long we've held current position
    hold_counter = pd.Series(0, index=df.index)
    current_hold = 0
    
    for i in range(len(position)):
        if i == 0:
            current_hold = 1
        elif position_change.iloc[i]:
            current_hold = 1
        else:
            current_hold += 1
        
        hold_counter.iloc[i] = current_hold
    
    # Don't allow new signals until minimum hold period
    min_hold_mask = hold_counter < params['min_hold_hours']
    position = np.where(
        min_hold_mask & neutral_zone, 
        position.shift(1).fillna(0), 
        position
    )
    position = pd.Series(position, index=df.index)
    
    # 13. FINAL ADJUSTMENTS AND CLIPPING
    # Ensure we don't stay neutral when trend is strong
    position = np.where(
        (position == 0) & strong_bull, 
        MAX_LEVERAGE * 0.4, 
        position
    )
    position = np.where(
        (position == 0) & strong_bear, 
        -MAX_LEVERAGE * 0.4, 
        position
    )
    
    # Clip to valid range
    position = pd.Series(position, index=df.index).clip(-MAX_LEVERAGE, MAX_LEVERAGE)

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