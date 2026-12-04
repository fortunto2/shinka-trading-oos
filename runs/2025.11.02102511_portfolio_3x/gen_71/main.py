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
    Adaptive Strategy v4 - Target APR > 40% and Calmar > 6
    
    Key enhancements from v3:
    1. Optimized Confidence Allocation
       - Linear multiplier: 0.45 + confidence*0.11 (range: 45%-100%)
       - Captures more upside while maintaining risk buffer
    
    2. Refined Divergence Detection
       - Added volume surge filter along with RSI conditions
       - Reduction reduced to 85% to avoid overcutting positions
    
    3. Enhanced Volume Surge Logic
       - Lowered z-score boundary from 1.5 to 1.3
       - Added volatility-weighted adjustment to detect meaningful surges
    
    4. Adaptive Asset-Specific RSI
       - Warmer settings for BTC (52-48) and SOL (50-50) thresholds
       - Maintains strict ETH (50-50) thresholds for quality signals
    
    5. Balanced Volatility Scaling
       - Reduction triggers only at vol_factor > 1.4 (vs 1.2)
       - More position exposure during moderate volatility regimes
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    # Import VectorBT for indicators
    import vectorbt as vbt
    
    # ===== 1. VOLATILITY MEASUREMENT =====
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # ===== 2. CORE TREND WITH ENHANCED HYSTERESIS =====
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    ema_diff = (ema_fast - ema_slow) / close
    
    base_hysteresis = 0.003
    # Improved damping function for smoother adjustments
    tanh_adjust = np.tanh(vol_factor - 1)
    adaptive_hysteresis = base_hysteresis * (0.7 + 0.3 * tanh_adjust)
    
    strong_bull = ema_diff > adaptive_hysteresis
    strong_bear = ema_diff < -adaptive_hysteresis
    neutral_zone = (ema_diff >= -adaptive_hysteresis) & (ema_diff <= adaptive_hysteresis)
    
    base_position = pd.Series(0.0, index=df.index)
    base_position[strong_bull] = MAX_LEVERAGE
    base_position[strong_bear] = -MAX_LEVERAGE
    base_position[neutral_zone] = np.nan
    base_position = base_position.ffill().fillna(0)
    
    # ===== 3. ENHANCED CONFIRMATION SIGNALS =====
    vol_ma = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std().replace(0, 1e-5)
    vol_zscore = (volume - vol_ma) / vol_std
    # Lowered z-boundary + volatility scaling
    vol_threshold = 1.3 - vol_factor.clip(0.8, 1.5)/10
    vol_surge = vol_zscore > vol_threshold
    
    rsi_1h = vbt.RSI.run(close, window=14).rsi
    rsi_4h = vbt.RSI.run(close.resample('4h').last().ffill(), window=14).rsi.reindex(close.index, method='ffill')
    
    # Warmer RSI thresholds for BTC/SOL, strict for ETH
    if 'BTC' in df.columns:
        rsi_bull = rsi_1h > 52 and rsi_4h > 48
        rsi_bear = rsi_1h < 48 and rsi_4h < 52
    elif 'SOL' in df.columns:
        rsi_bull = rsi_1h > 50
        rsi_bear = rsi_1h < 50
    else:  # ETH
        rsi_bull = rsi_1h > 50
        rsi_bear = rsi_1h < 50
    
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(5)
    obv_conf = pd.Series(0, index=df.index)
    obv_conf[(obv_slope > 0) & (base_position > 0)] = 1
    obv_conf[(obv_slope < 0) & (base_position < 0)] = 1
    
    funding_conf = pd.Series(1, index=df.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        if 'BTC' in df.columns: funding_threshold = 0.00009
        elif 'SOL' in df.columns: funding_threshold = 0.00013
        else: funding_threshold = 0.00011
        funding_conf = (funding.abs() < funding_threshold).astype(int)

    # ===== 4. OPTIMIZED CONFIDENCE SCORING =====
    confidence = (
        vol_surge.astype(int) + 
        ((base_position > 0) & rsi_bull).astype(int) +
        ((base_position < 0) & rsi_bear).astype(int) +
        obv_conf +
        funding_conf
    )
    
    # Linear mapping from 0-5 confidence to 45%-100% allocation
    confidence_multiplier = 0.45 + confidence * 0.11
    position = base_position * confidence_multiplier

    # ===== 5. PRECISE DIVERGENCE DETECTION =====
    rsi_smooth = rsi_1h.rolling(3).mean()
    price_peak = close.rolling(15).max()
    price_trough = close.rolling(15).min()
    rsi_peak = rsi_smooth.rolling(15).max()
    rsi_trough = rsi_smooth.rolling(15).min()
    
    # Added volume filter for stronger confirmation
    bearish_div = ((close >= price_peak) & (rsi_smooth < rsi_peak * 0.95) & 
                  (volume < vol_ma * 0.8)).rolling(3).sum() >= 1
    bullish_div = ((close <= price_trough) & (rsi_smooth > rsi_trough * 1.05) & 
                  (volume < vol_ma * 0.8)).rolling(3).sum() >= 1
    
    # Reduced position cut to maintain more exposure
    div_reduction = 0.85
    position[bearish_div & (position > 0)] *= div_reduction
    position[bullish_div & (position < 0)] *= div_reduction

    # ===== 6. BALANCED VOLATILITY SCALING =====
    # Higher threshold before applying reduction
    vol_reduction = pd.Series(0, index=df.index)
    vol_reduction[vol_factor > 1.4] = 0.2
    vol_reduction[vol_factor > 1.7] = 0.4
    vol_reduction[vol_factor > 2.0] = 0.6

    # Apply slightly more reduction to SOL only
    if 'SOL' in df.columns:
        vol_reduction[vol_reduction > 0] *= 1.15
        
    position *= (1 - vol_reduction.clip(0, 0.8))

    # ===== 7. POSITION OPTIMIZATION =====
    return position.rolling(3, min_periods=1).mean().clip(-MAX_LEVERAGE, MAX_LEVERAGE)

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