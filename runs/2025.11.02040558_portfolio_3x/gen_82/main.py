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


def hurst_exponent(ts):
    """Calculate Hurst exponent to determine if series is trending, mean-reverting or random."""
    lags = range(2, min(100, len(ts)//3))
    if len(lags) < 2:
        return 0.5
        
    tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
    tau = np.array(tau)
    lags = np.array(lags)
    
    # Remove zeros and infinities
    valid_idx = (tau > 0) & (lags > 0)
    if np.sum(valid_idx) < 2:
        return 0.5
        
    tau = tau[valid_idx]
    lags = lags[valid_idx]
    
    log_tau = np.log(tau)
    log_lags = np.log(lags)
    
    # Fit linear regression
    slope = np.polyfit(log_lags, log_tau, 1)[0]
    hurst = slope * 0.5
    return hurst


def calculate_simple_signals(df: pd.DataFrame) -> pd.Series:
    """
    Calculate adaptive momentum-divergence position signal with regime detection.

    This strategy features:
    1. Asset classification by volatility profile
    2. Multi-dimensional divergence analysis (OBV, RSI, MACD)
    3. Hurst exponent regime detection
    4. Volatility-adaptive thresholds
    5. Risk-managed position sizing
    6. Minimum holding period enforcement
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Calculate volatility profile to determine asset type
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()

    # Classify asset type based on volatility profile
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03

    # Set asset-specific parameters
    if is_btc:
        # BTC parameters - conservative
        obv_slope_period = 35
        min_price_move = 0.022
        hysteresis_base = 0.45
        min_hold_period = 18
        funding_band_multiplier = 2.7
    elif is_eth:
        # ETH parameters - balanced
        obv_slope_period = 30
        min_price_move = 0.019
        hysteresis_base = 0.38
        min_hold_period = 16
        funding_band_multiplier = 2.6
    else:  # SOL
        # SOL parameters - aggressive
        obv_slope_period = 22
        min_price_move = 0.014
        hysteresis_base = 0.28
        min_hold_period = 10
        funding_band_multiplier = 2.45

    # 2. Multi-dimensional divergence analysis
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close
    
    # OBV divergence signals
    bullish_obv_div = (obv_slope > 0) & (price_slope < 0) & (price_range > min_price_move)
    bearish_obv_div = (obv_slope < 0) & (price_slope > 0) & (price_range > min_price_move)
    
    # RSI divergence
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_slope = (rsi - rsi.shift(14)) / 14
    rsi_price_slope = (close - close.shift(14)) / 14
    bullish_rsi_div = (rsi_slope > 0) & (rsi < 30) & (rsi_price_slope < 0)
    bearish_rsi_div = (rsi_slope < 0) & (rsi > 70) & (rsi_price_slope > 0)
    
    # MACD divergence
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist
    macd_slope = (macd_hist - macd_hist.shift(9)) / 9
    macd_price_slope = (close - close.shift(9)) / 9
    bullish_macd_div = (macd_slope > 0) & (macd_hist < 0) & (macd_price_slope < 0)
    bearish_macd_div = (macd_slope < 0) & (macd_hist > 0) & (macd_price_slope > 0)

    # 3. Funding Rate Analysis
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    funding_extreme_long = funding_rate > (funding_ma + funding_band_multiplier * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - funding_band_multiplier * funding_std)
    
    # 4. Momentum and Trend Filter
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()
    price_trend_bull = (ema_8 > ema_21) & (ema_21 > ema_50)
    price_trend_bear = (ema_8 < ema_21) & (ema_21 < ema_50)
    
    # 5. Regime detection using Hurst exponent
    hurst_values = pd.Series(0.5, index=close.index)
    hurst_window = 120 if is_btc else 100 if is_eth else 80
    for i in range(24, len(close), 24):
        end_idx = min(i+24, len(close))
        if i >= hurst_window:
            h_val = hurst_exponent(close.iloc[i-hurst_window:i].values)
            hurst_values.iloc[i:end_idx] = h_val
    hurst_trending = hurst_values > 0.6
    hurst_mean_reverting = hurst_values < 0.4
    
    # 6. Composite signal generation
    div_signal = pd.Series(0.0, index=df.index)
    div_signal[bullish_obv_div] += 0.85
    div_signal[bearish_obv_div] -= 0.85
    div_signal[bullish_rsi_div] += 0.75
    div_signal[bearish_rsi_div] -= 0.75
    div_signal[bullish_macd_div] += 0.8
    div_signal[bearish_macd_div] -= 0.8
    
    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_extreme_long] = -1.05
    funding_signal[funding_extreme_short] = 1.05
    
    price_signal = pd.Series(0.0, index=df.index)
    price_signal[price_trend_bull] = 0.75
    price_signal[price_trend_bear] = -0.75
    
    raw_signal = div_signal + funding_signal + price_signal
    
    # 7. Adaptive thresholding based on regime
    vol_window = 65 if is_btc else 55 if is_eth else 45
    vol_median = atr_pct.rolling(vol_window).median()
    vol_factor = atr_pct / vol_median.replace(0, np.nan).fillna(method='bfill')
    adaptive_threshold = hysteresis_base * vol_factor.clip(0.6, 1.5)
    
    # Adjust thresholds in trending regimes
    adaptive_threshold[hurst_trending] *= 1.2
    adaptive_threshold[hurst_mean_reverting] *= 0.8

    # 8. Position determination
    position = pd.Series(0.0, index=df.index)
    strong_signal_multiplier = 1.35 * (0.92 if is_btc else 1.02 if is_eth else 1.25)
    
    strong_buy = raw_signal > strong_signal_multiplier
    strong_sell = raw_signal < -strong_signal_multiplier
    mod_buy = (raw_signal > adaptive_threshold) & (raw_signal <= strong_signal_multiplier)
    mod_sell = (raw_signal < -adaptive_threshold) & (raw_signal >= -strong_signal_multiplier)
    
    position[strong_buy] = 3.0
    position[strong_sell] = -3.0
    position[mod_b买] = 1.9
    position[mod_sell] = -1.9
    
    # Hold position in neutral zones
    neutral_zone = (raw_signal >= -adaptive_threshold) & (raw_signal <= adaptive_threshold)
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)
    
    # 9. Risk management
    # Volatility-based position sizing
    vol_reduction = 1 - (atr_pct / atr_pct.rolling(50).quantile(0.92)).clip(0, 0.45)
    position = position * vol_reduction
    
    # Trailing stop protection
    trailing_window = 24 if is_btc else 20 if is_eth else 16
    trailing_stop_level = atr_pct.rolling(trailing_window).mean() * 2
    high_since = close.rolling(trailing_window).max()
    low_since = close.rolling(trailing_window).min()
    
    long_positions = position > 0
    price_drop = (close / high_since - 1) < -trailing_stop_level
    position[long_positions & price_drop] *= 0.55
    
    short_positions = position < 0
    price_rise = (close / low_since - 1) > trailing_stop_level
    position[short_positions & price_rise] *= 0.55
    
    # 10. Trading frequency reduction
    position_changed = position.diff().abs() > 0.15
    hold_mask = position_changed.rolling(min_hold_period).sum() > 0
    position = position.where(hold_mask, position.shift(1))
    
    # Final processing
    position = position.ewm(span=2).mean()
    return position.clip(-3.0, 3.0)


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