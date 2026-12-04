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


def _get_asset_params(asset_name: str) -> Dict:
    """Get asset-specific parameters."""
    params = {
        'BTC': {
            'rsi_threshold_bull': 55,
            'rsi_threshold_bear': 45,
            'vol_scaling_factor': 0.9,
            'funding_threshold': 0.00008,
            'ema_exhaustion_threshold': 0.08
        },
        'ETH': {
            'rsi_threshold_bull': 52,
            'rsi_threshold_bear': 48,
            'vol_scaling_factor': 1.0,
            'funding_threshold': 0.00010,
            'ema_exhaustion_threshold': 0.07
        },
        'SOL': {
            'rsi_threshold_bull': 53,
            'rsi_threshold_bear': 47,
            'vol_scaling_factor': 1.2,
            'funding_threshold': 0.00012,
            'ema_exhaustion_threshold': 0.09
        }
    }
    return params.get(asset_name, params['ETH'])  # Default to ETH parameters


def _calculate_trend_signals(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate EMA-based trend signals with hysteresis."""
    close = df['close']
    
    # EMA crossover with hysteresis
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    ema_diff = (ema_fast - ema_slow) / close
    hysteresis_band = 0.003

    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    return strong_bull, strong_bear, neutral_zone


def _calculate_momentum_signals(df: pd.DataFrame, asset_params: Dict) -> Tuple[pd.Series, pd.Series]:
    """Calculate RSI-based momentum signals."""
    close = df['close']
    
    # RSI momentum
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bull = rsi > asset_params['rsi_threshold_bull']
    rsi_bear = rsi < asset_params['rsi_threshold_bear']

    return rsi_bull, rsi_bear


def _calculate_volume_signals(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Calculate volume-based confirmation signals."""
    close = df['close']
    volume = df['volume']
    
    # Volume surge
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5
    
    # OBV momentum
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(5)
    obv_bull = obv_slope > 0
    obv_bear = obv_slope < 0

    return vol_surge, obv_bull


def _calculate_volatility_scaling(df: pd.DataFrame, asset_params: Dict) -> pd.Series:
    """Calculate volatility-based position scaling."""
    high = df['high']
    low = df['low']
    close = df['close']
    
    # ATR-based volatility scaling
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Smooth convex scaling function
    vol_reduction = np.tanh(np.maximum(0, vol_factor - 1.0) * 2) * 0.75
    vol_scaling = 1 - vol_reduction * asset_params['vol_scaling_factor']

    return vol_scaling


def _calculate_trend_exhaustion(df: pd.DataFrame, ema_slow: pd.Series, asset_params: Dict) -> pd.Series:
    """Calculate trend exhaustion adjustment."""
    close = df['close']
    
    # Distance from EMA
    distance_from_ema = (close - ema_slow) / ema_slow
    threshold = asset_params['ema_exhaustion_threshold']
    
    # Gradual exhaustion scaling
    long_exhaustion = np.maximum(0, distance_from_ema - threshold) / threshold
    short_exhaustion = np.maximum(0, -distance_from_ema - threshold) / threshold
    
    exhaustion_scaling = 1 - 0.5 * np.minimum(1, np.maximum(long_exhaustion, short_exhaustion))
    
    return exhaustion_scaling


def calculate_simple_signals(df: pd.DataFrame) -> pd.Series:
    """
    Adaptive Multi-Asset Strategy with Modular Signal Processing
    
    This strategy combines multiple signals through a modular approach:
    1. Trend identification using EMA crossover with hysteresis
    2. Momentum confirmation with RSI
    3. Volume validation with OBV and surge detection
    4. Funding rate contrarian signal (if available)
    5. Adaptive position sizing based on signal convergence
    6. Volatility-adjusted risk management
    7. Trend exhaustion protection
    
    Key improvements:
    - Modular architecture for better maintainability
    - Asset-specific parameter optimization
    - Smooth volatility scaling function
    - Enhanced trend exhaustion mechanism
    - Improved confidence aggregation
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # Determine asset type for parameter customization
    asset_name = 'ETH'  # Default
    if 'BTC' in df.columns:
        asset_name = 'BTC'
    elif 'SOL' in df.columns:
        asset_name = 'SOL'
    
    asset_params = _get_asset_params(asset_name)

    # 1. TREND SIGNALS
    strong_bull, strong_bear, neutral_zone = _calculate_trend_signals(df)
    
    # Base position from EMA trend
    base_position = pd.Series(0.0, index=df.index)
    base_position[strong_bull] = MAX_LEVERAGE
    base_position[strong_bear] = -MAX_LEVERAGE
    base_position[neutral_zone] = np.nan
    base_position = base_position.ffill().fillna(0)

    # 2. MOMENTUM SIGNALS
    rsi_bull, rsi_bear = _calculate_momentum_signals(df, asset_params)

    # 3. VOLUME SIGNALS
    vol_surge, obv_bull = _calculate_volume_signals(df)

    # 4. FUNDING RATE SIGNAL (if available)
    funding_bull = pd.Series(True, index=df.index)
    funding_bear = pd.Series(True, index=df.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_threshold = asset_params['funding_threshold']
        
        # Contrarian funding signals
        funding_bull = funding < funding_threshold
        funding_bear = funding > -funding_threshold

    # 5. CONFIDENCE SCORING
    # Calculate individual signal strengths
    ema_signals = pd.Series(0.0, index=df.index)
    ema_signals[strong_bull] = 1.0
    ema_signals[strong_bear] = -1.0
    
    # Momentum confirmation (only when trend exists)
    momentum_conf = pd.Series(0.0, index=df.index)
    momentum_conf[(rsi_bull & (base_position > 0)) | (rsi_bear & (base_position < 0))] = 1.0
    
    # Volume confirmation (only when trend exists)
    volume_conf = pd.Series(0.0, index=df.index)
    volume_conf[(vol_surge & obv_bull & (base_position > 0)) | 
                (vol_surge & ~obv_bull & (base_position < 0))] = 1.0
    
    # Funding confirmation (only when trend exists)
    funding_conf = pd.Series(0.0, index=df.index)
    funding_conf[(funding_bull & (base_position > 0)) | (funding_bear & (base_position < 0))] = 1.0
    
    # Aggregate confidence (0 to 4 signals)
    confidence = momentum_conf + volume_conf + funding_conf
    # Add base trend signal (always contributes 1 when not neutral)
    confidence = confidence + (base_position != 0).astype(float)
    
    # Non-linear confidence mapping (1-4 signals to 0.5-1.0 leverage multiplier)
    confidence_multiplier = 0.5 + (confidence / 4.0) * 0.5

    # 6. POSITION CONSTRUCTION
    position = base_position * confidence_multiplier

    # 7. VOLATILITY SCALING
    vol_scaling = _calculate_volatility_scaling(df, asset_params)
    position = position * vol_scaling

    # 8. TREND EXHAUSTION
    ema_slow = close.ewm(span=21, adjust=False).mean()
    exhaustion_scaling = _calculate_trend_exhaustion(df, ema_slow, asset_params)
    position = position * exhaustion_scaling

    # 9. POSITION SMOOTHING
    position = position.rolling(5, min_periods=1).mean()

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