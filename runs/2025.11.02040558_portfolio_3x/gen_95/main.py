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
    Calculate adaptive momentum-divergence driven position signal.

    This strategy focuses on:
    1. Multi-dimensional divergence analysis (OBV, RSI, MACD)
    2. Regime-aware adaptive thresholds using volatility and trend characteristics
    3. Risk-managed momentum amplification
    4. Continuous position adjustment with reduced whipsaw trades

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # Asset classification by volatility profile
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03

    # 1. Multi-dimensional divergence analysis with asset-specific parameters

    # Set divergence periods based on asset volatility
    obv_period = 20 if is_btc else (18 if is_eth else 14)
    rsi_period = 14 if is_btc else (12 if is_eth else 10)
    macd_period = 9 if is_btc else (8 if is_eth else 7)

    # OBV divergence
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.ewm(span=20).mean()
    obv_slope = (obv - obv.shift(obv_period)) / obv_period
    price_slope = (close - close.shift(obv_period)) / obv_period

    # RSI divergence
    rsi = vbt.RSI.run(close, window=rsi_period).rsi
    rsi_ma = rsi.ewm(span=rsi_period).mean()
    rsi_slope = (rsi - rsi.shift(rsi_period)) / rsi_period
    rsi_price_slope = (close - close.shift(rsi_period)) / rsi_period

    # MACD divergence
    macd_obj = vbt.MACD.run(close, 12, 26, 9)
    macd_line = macd_obj.macd
    macd_signal = macd_obj.signal
    macd_hist = macd_obj.hist
    macd_slope = (macd_hist - macd_hist.shift(macd_period)) / macd_period
    macd_price_slope = (close - close.shift(macd_period)) / macd_period

    # Combined divergence signals with asset-specific thresholds
    obv_threshold = 0.005 if is_btc else (0.007 if is_eth else 0.01)
    rsi_threshold = 0.01 if is_btc else (0.015 if is_eth else 0.02)
    macd_threshold = 0.008 if is_btc else (0.01 if is_eth else 0.015)

    bullish_obv_div = (obv_slope > obv_threshold) & (price_slope < -obv_threshold)
    bearish_obv_div = (obv_slope < -obv_threshold) & (price_slope > obv_threshold)

    bullish_rsi_div = (rsi_slope > rsi_threshold) & (rsi < 30) & (rsi_price_slope < -rsi_threshold)
    bearish_rsi_div = (rsi_slope < -rsi_threshold) & (rsi > 70) & (rsi_price_slope > rsi_threshold)

    bullish_macd_div = (macd_slope > macd_threshold) & (macd_hist < 0) & (macd_price_slope < -macd_threshold)
    bearish_macd_div = (macd_slope < -macd_threshold) & (macd_hist > 0) & (macd_price_slope > macd_threshold)

    # 2. Regime detection for adaptive thresholds
    returns = close.pct_change()

    # Volatility regime - rolling quantiles
    low_vol_quantile = atr_pct.rolling(100).quantile(0.25)
    high_vol_quantile = atr_pct.rolling(100).quantile(0.75)

    # Trend regime - based on 50-period EMA slope
    ema_50 = close.ewm(span=50).mean()
    ema_slope = ema_50.diff(10) / 10
    trending_up = ema_slope > 0
    trending_down = ema_slope < 0

    # Hurst exponent with asset-specific window sizes
    hurst_window = 100 if is_btc else (80 if is_eth else 50)
    hurst_values = pd.Series(0.5, index=close.index)
    for i in range(24, len(close), 24):
        end_idx = min(i+24, len(close))
        if i >= hurst_window:
            h_val = hurst_exponent(close.iloc[i-hurst_window:i].values)
            hurst_values.iloc[i:end_idx] = h_val
    hurst_trending = hurst_values > 0.6
    hurst_mean_reverting = hurst_values < 0.4

    # 3. Momentum confirmation with risk management
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()

    # Momentum strength with normalization and volatility adjustment
    momentum_ratio = ema_8 / ema_21
    base_strength = (momentum_ratio - 1) * 100
    # Scale momentum strength by volatility
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    momentum_strength = base_strength * np.sqrt(vol_factor.clip(0.5, 2.0))

    # 4. Composite signal generation with adaptive thresholds

    # Base divergence signal weighting
    div_signal = pd.Series(0.0, index=df.index)
    div_signal[bullish_obv_div] += 0.5
    div_signal[bearish_obv_div] -= 0.5
    div_signal[bullish_rsi_div] += 0.7
    div_signal[bearish_rsi_div] -= 0.7
    div_signal[bullish_macd_div] += 0.8
    div_signal[bearish_macd_div] -= 0.8

    # Momentum signal with asset-specific thresholds
    momentum_threshold = 2.0 if is_btc else (2.5 if is_eth else 3.0)
    momentum_signal = pd.Series(0.0, index=df.index)
    momentum_signal[momentum_strength > momentum_threshold] = 1.0
    momentum_signal[momentum_strength < -momentum_threshold] = -1.0
    momentum_signal[(momentum_strength > 0) & (momentum_strength <= momentum_threshold)] = 0.5
    momentum_signal[(momentum_strength < 0) & (momentum_strength >= -momentum_threshold)] = -0.5

    # Funding rate contrarian signal
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    extreme_funding_long = funding_rate > (funding_ma + 2 * funding_std)
    extreme_funding_short = funding_rate < (funding_ma - 2 * funding_std)

    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[extreme_funding_long] = -1.0
    funding_signal[extreme_funding_short] = 1.0

    # Combined base signal
    base_signal = div_signal + momentum_signal + funding_signal

    # 5. Adaptive thresholding based on regime

    # Adjust thresholds based on volatility regime
    low_vol_env = atr_pct < low_vol_quantile
    high_vol_env = atr_pct > high_vol_quantile

    # Base thresholds with asset-specific adjustments
    strong_zone_base = 1.2
    moderate_zone_base = 0.4

    # Adjust for volatility environment
    strong_zone = pd.Series(strong_zone_base, index=df.index)
    moderate_zone = pd.Series(moderate_zone_base, index=df.index)

    # Wider zones in high volatility to reduce false signals
    strong_zone[high_vol_env] = strong_zone_base * 1.5
    moderate_zone[high_vol_env] = moderate_zone_base * 1.5

    # Tighter zones in low volatility for responsiveness
    strong_zone[low_vol_env] = strong_zone_base * 0.7
    moderate_zone[low_vol_env] = moderate_zone_base * 0.7

    # Further adjustments for trending environments
    strong_zone[hurst_trending] = strong_zone * 1.2
    moderate_zone[hurst_trending] = moderate_zone * 1.2

    # 6. Position determination with momentum amplification
    position = pd.Series(0.0, index=df.index)

    # Strong signals
    strong_buy = base_signal > strong_zone
    strong_sell = base_signal < -strong_zone

    # Moderate signals
    mod_buy = (base_signal > moderate_zone) & (base_signal <= strong_zone)
    mod_sell = (base_signal < -moderate_zone) & (base_signal >= -strong_zone)

    # Weak signals
    weak_buy = (base_signal > 0) & (base_signal <= moderate_zone)
    weak_sell = (base_signal < 0) & (base_signal >= -moderate_zone)

    position[strong_buy] = 3.0
    position[strong_sell] = -3.0
    position[mod_buy] = 2.0
    position[mod_sell] = -2.0
    position[weak_buy] = 1.0
    position[weak_sell] = -1.0

    # 7. Risk management adjustments

    # Reduce position size during high volatility
    vol_reduction = 1 - (atr_pct / atr_pct.rolling(50).quantile(0.9)).clip(0, 0.5)
    position = position * vol_reduction

    # Trailing volatility-based stops with asset-specific multipliers
    stop_multiplier = 2.0 if is_btc else (2.2 if is_eth else 3.0)
    trailing_stop_level = atr_pct.rolling(24).mean() * stop_multiplier
    high_since_position = close.rolling(24).max()
    low_since_position = close.rolling(24).min()

    # Reduce long positions when price drops significantly
    long_positions = position > 0
    price_drop = (close / high_since_position - 1) < -trailing_stop_level
    position[long_positions & price_drop] = position[long_positions & price_drop] * 0.5

    # Reduce short positions when price rises significantly
    short_positions = position < 0
    price_rise = (close / low_since_position - 1) > trailing_stop_level
    position[short_positions & price_rise] = position[short_positions & price_rise] * 0.5

    # Enhance positions in trending directions
    trend_boost = pd.Series(1.0, index=df.index)
    trend_boost[trending_up & (position > 0)] = 1.2
    trend_boost[trending_down & (position < 0)] = 1.2
    position = position * trend_boost

    # Counter-trend positions reduced
    counter_trend_reduce = pd.Series(1.0, index=df.index)
    counter_trend_reduce[trending_up & (position < 0)] = 0.7
    counter_trend_reduce[trending_down & (position > 0)] = 0.7
    position = position * counter_trend_reduce

    # 8. Position smoothing to reduce turnover
    position = position.ewm(span=3).mean()

    # 9. Enforce minimum holding period to reduce fees
    min_hold = 12
    position_change = position.diff().abs() > 0.2
    recent_change = position_change.rolling(min_hold).sum() > 0
    position = position.where(recent_change, position.shift(1))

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