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
    Calculate adaptive momentum-driven breakout position signal.

    Key improvements over previous version:
    1. Asset-specific parameter sets optimized for volatility profiles
    2. Continuous position sizing based on signal confirmation strength
    3. Exponential scaling for strong momentum regimes (non-linear response)
    4. Adaptive hysteresis based on volatility regime
    
    Targets 100-1000% APR while maintaining Calmar > 6.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Calculate asset volatility profile to determine appropriate parameters
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()

    # Determine asset type based on volatility profile
    is_btc = avg_atr_pct < 0.015
    is_eth = (avg_atr_pct >= 0.015) & (avg_atr_pct < 0.025)
    is_sol = avg_atr_pct >= 0.025

    # Set asset-specific parameters
    if is_btc:
        # BTC parameters (less volatile)
        obv_slope_period = 40
        ema_fast_period = 12
        ema_slow_period = 50
        min_price_move = 0.025
        hysteresis_base = 0.5
        min_hold_period = 24
    elif is_eth:
        # ETH parameters (medium volatility)
        obv_slope_period = 35
        ema_fast_period = 10
        ema_slow_period = 40
        min_price_move = 0.02
        hysteresis_base = 0.4
        min_hold_period = 18
    else:  # SOL
        # SOL parameters (more volatile - optimized for momentum capture)
        obv_slope_period = 25
        ema_fast_period = 8
        ema_slow_period = 21
        min_price_move = 0.015
        hysteresis_base = 0.3
        min_hold_period = 12

    # 2. Enhanced Multi-dimensional divergence analysis with asset-specific tuning
    
    # OBV divergence
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=12).mean()
    
    # Price slope for comparison
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=12).mean()
    
    # Price move requirement adjusted for asset volatility
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close
    
    # Enhanced divergence signals with stricter filters
    bullish_div = (
        (obv_slope_smooth > 0) &
        (price_slope_smooth < 0) &
        (price_range > min_price_move)
    )
    bearish_div = (
        (obv_slope_smooth < 0) &
        (price_slope_smooth > 0) &
        (price_range > min_price_move)
    )
    
    # RSI for additional confirmation
    rsi = vbt.RSI.run(close, window=14).rsi
    bullish_rsi_div = (rsi < 30) & (rsi > rsi.shift(5)) & (close < close.shift(5))
    bearish_rsi_div = (rsi > 70) & (rsi < rsi.shift(5)) & (close > close.shift(5))
    
    # MACD for momentum confirmation
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist
    bullish_macd_div = (macd_hist > macd_hist.shift(5)) & (macd_hist < 0) & (close < close.shift(5))
    bearish_macd_div = (macd_hist < macd_hist.shift(5)) & (macd_hist > 0) & (close > close.shift(5))
    
    # 3. Multi-Timeframe Momentum Filter
    
    # Asset-specific EMAs for better signal alignment
    ema_fast = close.ewm(span=ema_fast_period).mean()
    ema_slow = close.ewm(span=ema_slow_period).mean()
    
    # EMA slope for trend confirmation
    ema_fast_slope = ema_fast.diff(5)
    ema_slow_slope = ema_slow.diff(5)
    
    # Multi-tier trend confirmation
    price_trend_bull = (
        (ema_fast > ema_slow) &
        (ema_fast_slope > 0) &
        (ema_slow_slope > 0)
    )
    price_trend_bear = (
        (ema_fast < ema_slow) &
        (ema_fast_slope < 0) &
        (ema_slow_slope < 0)
    )
    
    # Momentum strength with normalization - critical for position scaling
    momentum_ratio = ema_fast / ema_slow
    momentum_strength = (momentum_ratio - 1).abs()
    
    # 4. Volatility and Trend Regime Detection
    
    # Volatility regime based on ATR percentiles
    vol_threshold_low = atr_pct.rolling(50).quantile(0.25)
    vol_threshold_high = atr_pct.rolling(50).quantile(0.85)
    low_vol_env = atr_pct < vol_threshold_low
    high_vol_env = atr_pct > vol_threshold_high
    
    # Trend strength measurement with continuous values
    trend_strength = (ema_fast - ema_slow) / ema_slow
    strong_trend = trend_strength.abs() > trend_strength.rolling(50).quantile(0.8)
    trending_up = trend_strength > 0
    trending_down = trend_strength < 0
    
    # 5. Funding Rate Analysis with Momentum Confirmation
    
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    
    # Wider bands appropriate for each asset volatility profile
    multiplier = 2.5 if is_sol else 2.0  # SOL more sensitive to funding extremes
    
    funding_extreme_long = funding_rate > (funding_ma + multiplier * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - multiplier * funding_std)
    
    # Only fade extreme funding when momentum confirms reversal
    funding_reversal_bull = (
        (funding_rate < funding_ma) & 
        (close < close.ewm(span=ema_fast_period).mean())
    )
    funding_reversal_bear = (
        (funding_rate > funding_ma) & 
        (close > close.ewm(span=ema_fast_period).mean())
    )
    
    # 6. Composite Signal Generation with Adaptive Thresholds
    
    # Base signal components with calibrated weights
    obv_signal = pd.Series(0.0, index=df.index)
    obv_signal[bullish_div] = 1.2
    obv_signal[bearish_div] = -1.2
    
    rsi_signal = pd.Series(0.0, index=df.index)
    rsi_signal[bullish_rsi_div] = 0.8
    rsi_signal[bearish_rsi_div] = -0.8
    
    macd_signal = pd.Series(0.0, index=df.index)
    macd_signal[bullish_macd_div] = 1.0
    macd_signal[bearish_macd_div] = -1.0
    
    trend_signal = pd.Series(0.0, index=df.index)
    trend_signal[price_trend_bull] = 1.0
    trend_signal[price_trend_bear] = -1.0
    
    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_extreme_long] = -1.8
    funding_signal[funding_extreme_short] = 1.8
    funding_signal[funding_reversal_bull] = 0.5
    funding_signal[funding_reversal_bear] = -0.5
    
    # Volume confirmation multiplier
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > (vol_ma * 1.8)
    vol_weak = volume < (vol_ma * 0.6)
    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.4
    vol_multiplier[vol_weak] = 0.6
    
    # Combined signal
    base_signal = obv_signal + rsi_signal + macd_signal + trend_signal + funding_signal
    
    # Enhanced adaptive hysteresis based on volatility and trend strength
    # Wider bands during high volatility, tighter during trending markets
    vol_factor = atr_pct / atr_pct.rolling(50).median()
    trend_factor = trend_strength.abs() / trend_strength.abs().rolling(50).quantile(0.9).clip(lower=0.001)
    
    # Dynamic threshold that widens during high volatility but narrows during strong trends
    adaptive_threshold = hysteresis_base * vol_factor.clip(0.7, 1.3) / trend_factor.clip(0.7, 1.3)
    
    # Apply hysteresis to reduce whipsaws
    position = pd.Series(0.0, index=df.index)
    
    # Strong signals (using asset-specific multipliers)
    strong_signal_multiplier = 1.4 * (1.3 if is_sol else 1.0)
    strong_buy = base_signal > (strong_signal_multiplier * (1.1 if is_btc else 1.0))
    strong_sell = base_signal < -(strong_signal_multiplier * (1.1 if is_btc else 1.0))
    
    # Moderate signals
    mod_buy = (base_signal > adaptive_threshold) & (base_signal <= strong_signal_multiplier)
    mod_sell = (base_signal < -adaptive_threshold) & (base_signal >= -strong_signal_multiplier)
    
    # Neutral zone (smaller for SOL to capture more momentum)
    neutral = (base_signal >= -adaptive_threshold) & (base_signal <= adaptive_threshold)
    
    position[strong_buy] = 3.0
    position[strong_sell] = -3.0
    position[mod_buy] = 2.0
    position[mod_sell] = -2.0
    
    # Maintain previous position in neutral zone to reduce whipsaws
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)
    
    # 7. Advanced Position Sizing with Exponential Scaling
    
    # Calculate momentum Z-score for statistical significance
    momentum_zscore = (momentum_strength - momentum_strength.rolling(50).mean()) / momentum_strength.rolling(50).std()
    
    # Non-linear scaling factor that increases more rapidly for strong signals
    # Using exponential function: e^(0.3 * zscore) gives scale factor between ~0.55 and ~1.82
    momentum_scaling = np.exp(momentum_zscore.clip(-2, 2) * 0.3)
    
    # Special boost for SOL during strong momentum with confirmation
    if is_sol:
        strong_momentum_surge = (momentum_zscore > 1.5) & (vol_surge)
        momentum_scaling[strong_momentum_surge] = np.exp(1.8)  # ~6.0x boost
    
    # Asset-specific momentum sensitivity adjustment
    if is_btc:
        # BTC needs less aggressive scaling due to lower volatility
        momentum_scaling = 1 + (momentum_scaling - 1) * 0.7
    elif is_sol:
        # SOL can handle more aggressive scaling due to higher volatility
        momentum_scaling = 1 + (momentum_scaling - 1) * 1.3
    
    # Apply volume confirmation
    position = position * vol_multiplier
    
    # Apply momentum scaling with non-linear response
    position = position * momentum_scaling
    
    # 8. Volatility-Aware Risk Management
    
    # Smoother volatility reduction - less aggressive than previous implementation
    vol_reduction = 1 - (atr_pct / atr_pct.rolling(50).quantile(0.95) - 1).clip(0, 0.3)
    position = position * vol_reduction
    
    # Special protection for SOL during extreme volatility
    if is_sol:
        extreme_vol = atr_pct > atr_pct.rolling(50).quantile(0.95)
        position[extreme_vol] = position[extreme_vol] * 0.8
    
    # 9. Adaptive Holding Period Based on Volatility
    
    # Reduce minimum holding period in high volatility for faster trend capture
    position_changed = position.diff().abs() > 0.1
    adjusted_min_hold = min_hold_period
    
    if high_vol_env.mean() > 0.2:  # If high volatility environment is persistent
        # Reduce holding period during SOL high volatility to capture more trends
        adjusted_min_hold = min_hold_period * 0.7 if is_sol else min_hold_period
    
    hold_mask = position_changed.rolling(int(adjusted_min_hold)).sum() > 0
    position = position.where(hold_mask, position.shift(1))
    
    # 10. Final Smoothing and Clipping
    
    # Much stronger smoothing for BTC, less for SOL
    smoothing_span = 5 if is_btc else (3 if is_eth else 2)
    position = position.ewm(span=smoothing_span).mean()
    
    # Final clipping to 3x leverage limit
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