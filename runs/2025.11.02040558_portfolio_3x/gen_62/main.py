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
    Calculate adaptive multi-asset position signal with enhanced signal processing.
    
    This strategy features:
    1. Enhanced asset classification using multiple volatility metrics
    2. Multi-indicator confirmation matrix for robust signal generation
    3. Dynamic volatility normalization for consistent risk positioning
    4. Adaptive position sizing based on confidence scoring
    5. Asset-specific optimization for performance tuning
    6. Improved holding period mechanisms

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Enhanced asset classification using volatility and trend persistence
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    returns = close.pct_change()
    
    # Long-term volatility measure
    long_vol = atr_pct.rolling(100).std()
    short_vol = atr_pct.rolling(20).std()
    vol_regime = short_vol / long_vol  # >1 means recent volatility higher than historical
    
    # Trend persistence measure
    trend_direction = np.sign(close.diff(20))
    trend_stability = (trend_direction == trend_direction.shift(5)).rolling(20).mean()
    
    # Comprehensive volatility profile
    vol_profile = atr_pct.rolling(50).mean()
    is_low_vol = vol_profile < vol_profile.quantile(0.33)
    is_high_vol = vol_profile > vol_profile.quantile(0.66)
    
    # Asset classification with hybrid approach
    avg_atr = vol_profile.mean()
    is_btc = avg_atr < 0.018
    is_eth = (avg_atr >= 0.018) & (avg_atr < 0.028)
    is_sol = avg_atr >= 0.028
    
    # Asset-specific parameter sets
    params = {}
    if is_btc:
        params.update({
            'trend_window': 50,
            'momentum_window': 20,
            'vol_window': 60,
            'min_price_move': 0.02,
            'hysteresis_base': 0.45,
            'base_hold_period': 20,
            'vol_sensitivity': 0.8
        })
    elif is_eth:
        params.update({
            'trend_window': 35,
            'momentum_window': 15,
            'vol_window': 45,
            'min_price_move': 0.015,
            'hysteresis_base': 0.35,
            'base_hold_period': 15,
            'vol_sensitivity': 1.0
        })
    else:  # SOL
        params.update({
            'trend_window': 25,
            'momentum_window': 10,
            'vol_window': 30,
            'min_price_move': 0.012,
            'hysteresis_base': 0.25,
            'base_hold_period': 10,
            'vol_sensitivity': 1.3
        })

    # 2. Multi-dimensional signal generation with confirmation filtering
    
    # Primary trend indicator
    ema_fast = close.ewm(span=params['trend_window']//3).mean()
    ema_medium = close.ewm(span=params['trend_window']).mean()
    ema_slow = close.ewm(span=params['trend_window']*2).mean()
    
    # Trend confirmation layers
    trend_up = (ema_fast > ema_medium) & (ema_medium > ema_slow)
    trend_down = (ema_fast < ema_medium) & (ema_medium < ema_slow)
    
    # Momentum indicators
    momentum_window = params['momentum_window']
    price_momentum = close.pct_change(momentum_window)
    roc_smooth = price_momentum.ewm(span=momentum_window//2).mean()
    
    # RSI for overbought/oversold conditions
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_oversold = rsi < 35
    rsi_overbought = rsi > 65
    
    # Volume flow analysis with refined OBV
    obv = vbt.OBV.run(close, volume).obv
    obv_slope_window = momentum_window * 2
    obv_slope = (obv - obv.shift(obv_slope_window)) / obv_slope_window
    obv_trend = obv_slope.ewm(span=momentum_window).mean()
    
    # Price slope for divergence detection
    price_slope = (close - close.shift(obv_slope_window)) / obv_slope_window
    price_trend = price_slope.ewm(span=momentum_window).mean()
    
    # Divergence detection with minimum move filter
    price_range = (close.rolling(obv_slope_window).max() - 
                   close.rolling(obv_slope_window).min()) / close
    
    bullish_div = ((obv_trend > 0) & (price_trend < 0) & 
                   (price_range > params['min_price_move']))
    bearish_div = ((obv_trend < 0) & (price_trend > 0) & 
                   (price_range > params['min_price_move']))
    
    # Funding rate analysis with dynamic thresholds
    funding_mean = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    
    # Adaptive funding thresholds based on recent volatility
    funding_threshold_mult = 2.0 + (0.5 if is_btc else (0.0 if is_eth else -0.3))
    extreme_funding_long = funding_rate > (funding_mean + funding_threshold_mult * funding_std)
    extreme_funding_short = funding_rate < (funding_mean - funding_threshold_mult * funding_std)
    
    # Funding trend reversal signals
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_mean)
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_mean)
    
    # Volatility regime signals
    vol_expansion = vol_regime > 1.1  # Recent volatility higher than normal
    vol_contraction = vol_regime < 0.9  # Recent volatility lower than normal
    
    # 3. Signal confirmation matrix for robust filtering
    
    # Bullish signal components
    trend_signal_bull = trend_up
    momentum_signal_bull = roc_smooth > 0
    rsi_signal_bull = rsi_oversold | (rsi < 50)
    div_signal_bull = bullish_div
    funding_signal_bull = extreme_funding_short | funding_reversal_bull
    vol_signal_bull = vol_contraction  # Favor long entries during low volatility
    
    # Bearish signal components
    trend_signal_bear = trend_down
    momentum_signal_bear = roc_smooth < 0
    rsi_signal_bear = rsi_overbought | (rsi > 50)
    div_signal_bear = bearish_div
    funding_signal_bear = extreme_funding_long | funding_reversal_bear
    vol_signal_bear = vol_expansion  # Favor short entries during high volatility
    
    # Signal confirmation scoring (0-5 scale)
    bull_score = (trend_signal_bull.astype(int) + 
                  momentum_signal_bull.astype(int) + 
                  rsi_signal_bull.astype(int) + 
                  div_signal_bull.astype(int) + 
                  funding_signal_bull.astype(int) +
                  vol_signal_bull.astype(int))
                  
    bear_score = (trend_signal_bear.astype(int) + 
                  momentum_signal_bear.astype(int) + 
                  rsi_signal_bear.astype(int) + 
                  div_signal_bear.astype(int) + 
                  funding_signal_bear.astype(int) +
                  vol_signal_bear.astype(int))
    
    # 4. Adaptive position sizing based on confidence
    
    # Base signal strength (normalized 0-3 scale)
    raw_signal = pd.Series(0.0, index=df.index)
    raw_signal[bull_score >= 4] = 3.0  # Strong buy
    raw_signal[(bull_score == 3)] = 2.0  # Moderate buy
    raw_signal[(bull_score == 2)] = 1.0  # Weak buy
    raw_signal[(bear_score == 2)] = -1.0  # Weak sell
    raw_signal[(bear_score == 3)] = -2.0  # Moderate sell
    raw_signal[bear_score >= 4] = -3.0  # Strong sell
    
    # Confidence adjustment based on agreement between indicators
    confidence = (bull_score - bear_score).abs() / 6.0  # Normalize to 0-1
    confidence = confidence.ewm(span=10).mean()  # Smooth confidence
    
    # 5. Dynamic volatility normalization
    
    # Volatility-adjusted thresholds
    vol_factor = atr_pct / atr_pct.rolling(params['vol_window']).median()
    adaptive_hysteresis = params['hysteresis_base'] * vol_factor.clip(0.5, 2.0)
    
    # Volatility-based position scaling
    vol_percentile = atr_pct.rolling(50).rank(pct=True)
    vol_scaling = 1.0 - vol_percentile * 0.4  # Reduce by up to 40% in high vol
    
    # 6. Asset-specific enhancements
    
    # BTC-specific protections
    if is_btc:
        # Reduce positions during high volatility expansions
        btc_vol_protect = vol_regime > 1.2
        vol_scaling[btc_vol_protect] *= 0.7
        
        # Whipsaw protection in consolidations
        consolidation = (ema_fast / ema_slow - 1).abs() < 0.01
        raw_signal[consolidation & (raw_signal.abs() < 2.0)] *= 0.5
    
    # ETH-specific momentum boosting
    if is_eth:
        # Boost momentum plays during strong trends
        strong_trend = (ema_fast / ema_slow - 1).abs() > 0.02
        momentum_boost = (roc_smooth.abs() / roc_smooth.abs().rolling(20).quantile(0.8)).clip(1.0, 2.0)
        raw_signal[strong_trend] = raw_signal[strong_trend] * momentum_boost[strong_trend]
    
    # SOL-specific volatility management
    if is_sol:
        # Aggressive volatility scaling
        sol_vol_scaling = 1.0 - vol_percentile * 0.6  # Up to 60% reduction
        vol_scaling = sol_vol_scaling
        
        # Cap positions during extreme volatility
        extreme_vol = vol_percentile > 0.9
        raw_signal[extreme_vol & (raw_signal.abs() > 2.0)] = np.sign(raw_signal[extreme_vol & (raw_signal.abs() > 2.0)]) * 2.0
    
    # Apply volatility scaling
    position = raw_signal * vol_scaling * confidence
    
    # 7. Advanced holding period mechanism
    
    # Dynamic hold period based on trend stability
    stability_factor = trend_stability.clip(0.3, 1.0)
    dynamic_hold = (params['base_hold_period'] * stability_factor).astype(int)
    
    # Minimum hold period enforcement with dynamic adjustment
    position_change = position.diff().abs() > 0.2
    hold_mask = pd.Series(False, index=df.index)
    
    for i in range(len(df)):
        if position_change.iloc[i]:
            hold_end = min(i + dynamic_hold.iloc[i], len(df))
            hold_mask.iloc[i:hold_end] = True
    
    # Preserve positions during hold periods unless overridden by strong signals
    strong_signal_override = (bull_score >= 5) | (bear_score >= 5)
    position_update = position.copy()
    position = position.where(hold_mask | strong_signal_override, position.shift(1))
    position = position.fillna(position_update)  # Fill initial NaN values
    
    # Additional smoothing to reduce micro-changes
    position = position.ewm(span=2).mean()
    
    # Final clipping
    position = position.clip(-3.0, 3.0)
    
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