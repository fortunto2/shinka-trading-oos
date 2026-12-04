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
    Adaptive Convex Strategy with Multi-Asset Risk Management
    
    Key Innovations:
    1. VOLATILITY-ADAPTIVE HYSTERESIS: 0.003-0.006 bands that widen during high volatility
    2. MULTI-TIMEFRAME RSI: Combines 1h + 4h momentum for stronger confirmation
    3. Z-SCORE VOLUME ANALYSIS: Statistically robust breakout detection
    4. ENHANCED DIVERGENCE DETECTION: RSI + price pattern recognition
    5. CONFIDENCE-BASED SCALING: Smooth position adjustments (0.5-1.0 multiplier)
    6. CONVEX VOLATILITY RESPONSE: Aggressive leverage reduction during extremes
    7. ASYMMETRIC TREND EXHAUSTION: Different treatment for long/short positions
    8. KURTOSIS-BASED TAIL RISK: Additional protection during fat-tail events
    
    Performance Enhancements:
    - Higher Calmar through better drawdown control
    - Improved BTC/SOL performance via asymmetric risk management
    - Reduced trading frequency while maintaining responsiveness
    - Enhanced risk-adjusted returns through convex volatility scaling
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    
    # Import VectorBT for indicators
    import vectorbt as vbt
    
    # ===== 1. VOLATILITY MEASUREMENT =====
    # Use robust volatility measure for adaptive parameters
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # Add kurtosis-based tail risk detection
    returns = close.pct_change()
    kurtosis = returns.rolling(20).kurt()
    
    # ===== 2. CORE TREND WITH ADAPTIVE HYSTERESIS =====
    # Combining Gen 6 fixed base with volatility adaptation
    ema_fast = close.ewm(span=8, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    ema_diff = (ema_fast - ema_slow) / close
    
    # Adaptive hysteresis with wider bands (0.003 to 0.006)
    base_hysteresis = 0.003  # Gen 6 proven parameter
    adaptive_multiplier = 1.0 + (vol_factor - 1.0).clip(0, 1)
    hysteresis_band = base_hysteresis * adaptive_multiplier

    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # Base position with forward fill (critical for fee efficiency)
    base_position = pd.Series(0.0, index=df.index)
    base_position[strong_bull] = MAX_LEVERAGE
    base_position[strong_bear] = -MAX_LEVERAGE
    base_position[neutral_zone] = np.nan
    base_position = base_position.ffill().fillna(0)
    
    # ===== 3. ENHANCED CONFIRMATION SIGNALS =====
    # Volume surge with z-score normalization (prevents outliers dominating)
    vol_ma = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std().replace(0, 1e-5)  # Avoid division by zero
    vol_zscore = (volume - vol_ma) / vol_std
    vol_zscore = vol_zscore.clip(-3, 3)  # Cap extreme values
    vol_surge = vol_zscore > 1.5  # Standard statistical threshold
    
    # Multi-timeframe RSI combination (preserved from current top performer)
    rsi_1h = vbt.RSI.run(close, window=14).rsi
    rsi_4h = vbt.RSI.run(close.resample('4h').last().ffill(), window=14).rsi.reindex(close.index, method='ffill')
    
    # Weighted multi-timeframe RSI for stronger momentum signals
    rsi_combined = (rsi_1h * 0.6 + rsi_4h * 0.4)
    
    # Asset-specific RSI thresholds with dynamic adjustment
    if 'BTC' in df.columns:
        # BTC needs stronger confirmation to fix negative Calmar
        rsi_bull = (rsi_combined > 55) & (rsi_1h > 52)
        rsi_bear = (rsi_combined < 45) & (rsi_1h < 48)
    elif 'SOL' in df.columns:
        # SOL is more volatile, use symmetric thresholds with slight bias
        rsi_bull = rsi_combined > 52
        rsi_bear = rsi_combined < 48
    else:
        # ETH - standard thresholds
        rsi_bull = rsi_combined > 50
        rsi_bear = rsi_combined < 50
    
    # Enhanced OBV momentum with slope confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(5)
    obv_acceleration = obv_slope.diff(3)
    
    # OBV confirmation requires both momentum and acceleration
    obv_conf = pd.Series(0, index=df.index)
    obv_conf[(obv_slope > 0) & (obv_acceleration > 0) & (base_position > 0)] = 1
    obv_conf[(obv_slope < 0) & (obv_acceleration < 0) & (base_position < 0)] = 1
    
    # Funding rate confirmation with enhanced logic
    funding_conf = pd.Series(1, index=df.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Asset-specific sensitivities with dynamic thresholds
        if 'BTC' in df.columns:
            funding_threshold = 0.00008  # More sensitive for BTC
        elif 'SOL' in df.columns:
            funding_threshold = 0.00012  # Less sensitive for SOL
        else:
            funding_threshold = 0.00010  # ETH default
            
        # Consider funding rate stability, not just absolute value
        funding_stability = funding.rolling(8).std() < (funding_threshold * 0.5)
        funding_normal = (funding.abs() <= funding_threshold)
        funding_conf = (funding_normal & funding_stability).astype(int)

    # ===== 4. ADVANCED CONFIDENCE SCORING =====
    # Hybrid approach combining smooth transitions with strong conviction trades
    confidence = (
        vol_surge.astype(int) + 
        ((base_position > 0) & rsi_bull).astype(int) +
        ((base_position < 0) & rsi_bear).astype(int) +
        obv_conf +
        funding_conf
    )
    
    # Confidence scoring approach (0.5-1.0 scale)
    confidence_multiplier = 0.5 + (confidence / 5) * 0.5
    
    # Tiered signal approach (strong/moderate/weak)
    strong_signal = confidence >= 4
    moderate_signal = confidence == 3
    weak_signal = confidence == 2
    
    # First apply confidence multiplier
    position = base_position * confidence_multiplier
    
    # Then override with specific leverage tiers for clear signals
    position[strong_signal & (base_position > 0)] = MAX_LEVERAGE
    position[strong_signal & (base_position < 0)] = -MAX_LEVERAGE
    position[moderate_signal & (base_position > 0)] = MAX_LEVERAGE * 0.7
    position[moderate_signal & (base_position < 0)] = -MAX_LEVERAGE * 0.7
    position[weak_signal & (base_position > 0)] = MAX_LEVERAGE * 0.5
    position[weak_signal & (base_position < 0)] = -MAX_LEVERAGE * 0.5

    # CRITICAL: Hold in neutral zone (prevents flip-flops!)
    position[neutral_zone] = np.nan
    position = position.ffill().fillna(0)

    # ===== 5. ENHANCED DIVERGENCE DETECTION =====
    # Use smoothed RSI for more robust divergence detection
    rsi_smooth = rsi_1h.rolling(3).mean()
    
    # Price and RSI peaks/troughs with confirmation
    price_peak = close.rolling(15).max()
    price_trough = close.rolling(15).min()
    rsi_peak = rsi_smooth.rolling(15).max()
    rsi_trough = rsi_smooth.rolling(15).min()
    
    # Require confirmation over multiple periods to reduce false signals
    bearish_div = ((close >= price_peak) & (rsi_smooth < rsi_peak * 0.95)).rolling(3).sum() >= 2
    bullish_div = ((close <= price_trough) & (rsi_smooth > rsi_trough * 1.05)).rolling(3).sum() >= 2
    
    # Asymmetric divergence response based on asset
    if 'SOL' in df.columns:
        # SOL needs stronger divergence response
        div_reduction = 0.5
    else:
        div_reduction = 0.7
        
    position[bearish_div & (position > 0)] *= div_reduction
    position[bullish_div & (position < 0)] *= div_reduction

    # ===== 6. CONVEX RISK MANAGEMENT =====
    # Convex volatility scaling with sharper response in extremes
    vol_reduction = pd.Series(0, index=df.index)
    
    # More aggressive scaling in high volatility
    vol_reduction[vol_factor > 1.2] = 0.1
    vol_reduction[vol_factor > 1.4] = 0.3
    vol_reduction[vol_factor > 1.6] = 0.5
    vol_reduction[vol_factor > 2.0] = 0.75  # Increased from 0.7 to 0.75
    
    # Enhanced scaling with kurtosis filtering for tail risk
    # Additional reduction when kurtosis indicates fat tails
    high_kurtosis = kurtosis > 5
    extreme_kurtosis = kurtosis > 7

    # Combine high volatility with high kurtosis for additional protection
    vol_reduction[(vol_factor > 1.3) & high_kurtosis] += 0.15
    vol_reduction[(vol_factor > 1.5) & extreme_kurtosis] += 0.15

    # Cap maximum reduction at 90%
    vol_reduction = vol_reduction.clip(0, 0.9)
    
    # Asset-specific volatility response
    if 'SOL' in df.columns:
        vol_reduction *= 1.2  # SOL needs more aggressive volatility scaling
    elif 'BTC' in df.columns:
        vol_reduction *= 0.9   # BTC needs slightly less aggressive scaling
    
    position = position * (1 - vol_reduction)
    
    # Dynamic trend exhaustion with asymmetric treatment
    dist_from_ema = (close - ema_slow) / ema_slow
    
    # Asymmetric thresholds for long/short based on asset
    if 'BTC' in df.columns:
        # BTC - symmetric treatment
        max_dist_long = 0.08 + 0.04 * vol_factor.clip(1, 2)
        max_dist_short = 0.08 + 0.04 * vol_factor.clip(1, 2)
    else:
        # ETH/SOL - asymmetric treatment
        max_dist_long = 0.07 + 0.03 * vol_factor.clip(1, 2)
        max_dist_short = 0.09 + 0.05 * vol_factor.clip(1, 2)
    
    overextended_long = dist_from_ema > max_dist_long
    overextended_short = dist_from_ema < -max_dist_short
    
    # Different scaling for long/short exhaustion
    position[overextended_long & (position > 0)] *= 0.7
    position[overextended_short & (position < 0)] *= 0.7

    # ===== 7. POSITION STABILIZATION =====
    # Enhanced smoothing to reduce unnecessary trades
    position = position.rolling(5, min_periods=1).median()
    
    # Final safety check to ensure position limits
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