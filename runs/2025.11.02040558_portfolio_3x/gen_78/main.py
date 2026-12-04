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
    Calculate adaptive momentum-divergence driven position signal with asset-specific optimization.

    This strategy combines:
    1. Multi-dimensional divergence analysis (OBV, RSI, MACD) with weighted signals
    2. Regime-aware adaptive thresholds using volatility and trend characteristics
    3. Asset-specific parameter tuning based on volatility profile
    4. Enhanced funding rate analysis with wider bands
    5. Risk-managed momentum amplification with trailing stops
    6. Continuous position adjustment with reduced whipsaw trades

    Returns position target from -3.0 to +3.0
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
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03

    # Set asset-specific parameters
    if is_btc:
        # BTC parameters (less volatile, needs less sensitive signals)
        obv_slope_period = 40
        rsi_window = 16
        macd_fast = 14
        macd_slow = 30
        min_price_move = 0.025
        hysteresis_base = 0.5
        min_hold_period = 24
        funding_std_mult = 3.0
    elif is_eth:
        # ETH parameters (medium volatility)
        obv_slope_period = 35
        rsi_window = 14
        macd_fast = 12
        macd_slow = 26
        min_price_move = 0.02
        hysteresis_base = 0.4
        min_hold_period = 18
        funding_std_mult = 2.8
    else:  # SOL
        # SOL parameters (more volatile, needs more responsive signals)
        obv_slope_period = 25
        rsi_window = 12
        macd_fast = 10
        macd_slow = 22
        min_price_move = 0.015
        hysteresis_base = 0.3
        min_hold_period = 12
        funding_std_mult = 2.5

    # 2. Multi-dimensional divergence analysis

    # OBV divergence with asset-specific period
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period

    # Minimum price move requirement for valid divergence
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close

    # Only consider divergences with significant price moves
    valid_divergence = price_range > min_price_move

    # RSI divergence
    rsi = vbt.RSI.run(close, window=rsi_window).rsi
    rsi_slope = (rsi - rsi.shift(rsi_window)) / rsi_window
    rsi_price_slope = (close - close.shift(rsi_window)) / rsi_window

    # MACD divergence
    macd_obj = vbt.MACD.run(close, macd_fast, macd_slow, 9)
    macd_hist = macd_obj.hist
    macd_slope = (macd_hist - macd_hist.shift(9)) / 9
    macd_price_slope = (close - close.shift(9)) / 9

    # Combined divergence signals with asset-specific filters
    bullish_obv_div = (obv_slope > 0) & (price_slope < 0) & valid_divergence
    bearish_obv_div = (obv_slope < 0) & (price_slope > 0) & valid_divergence

    bullish_rsi_div = (rsi_slope > 0) & (rsi < 30) & (rsi_price_slope < 0) & valid_divergence
    bearish_rsi_div = (rsi_slope < 0) & (rsi > 70) & (rsi_price_slope > 0) & valid_divergence

    bullish_macd_div = (macd_slope > 0) & (macd_hist < 0) & (macd_price_slope < 0) & valid_divergence
    bearish_macd_div = (macd_slope < 0) & (macd_hist > 0) & (macd_price_slope > 0) & valid_divergence

    # 3. Regime detection for adaptive thresholds
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close

    # Volatility regime - rolling quantiles with asset-specific window
    vol_window = 100 if is_btc else (80 if is_eth else 60)
    low_vol_quantile = atr_pct.rolling(vol_window).quantile(0.25)
    high_vol_quantile = atr_pct.rolling(vol_window).quantile(0.75)

    # Trend regime - based on EMA slope with asset-specific periods
    ema_period = 50 if is_btc else (45 if is_eth else 40)
    ema = close.ewm(span=ema_period).mean()
    ema_slope = ema.diff(10) / 10
    trending_up = ema_slope > 0
    trending_down = ema_slope < 0

    # Hurst exponent for additional regime classification (calculated every 24 periods for efficiency)
    hurst_values = pd.Series(0.5, index=close.index)
    hurst_window = 120 if is_btc else (100 if is_eth else 80)
    for i in range(24, len(close), 24):
        end_idx = min(i+24, len(close))
        if i >= hurst_window:
            h_val = hurst_exponent(close.iloc[i-hurst_window:i].values)
            hurst_values.iloc[i:end_idx] = h_val
    hurst_trending = hurst_values > 0.6
    hurst_mean_reverting = hurst_values < 0.4

    # 4. Momentum confirmation with risk management
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()

    # Momentum strength with normalization
    momentum_ratio = ema_fast / ema_slow
    momentum_strength = (momentum_ratio - 1) * 100  # Percentage difference

    # 5. Enhanced funding rate analysis with asset-specific parameters
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()

    # Wider bands for extreme funding rates (asset-specific)
    extreme_funding_long = funding_rate > (funding_ma + funding_std_mult * funding_std)
    extreme_funding_short = funding_rate < (funding_ma - funding_std_mult * funding_std)

    # Funding rate trend reversal signal with price confirmation
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma) & (close < close.ewm(span=20).mean())
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma) & (close > close.ewm(span=20).mean())

    # 6. Composite signal generation with adaptive thresholds

    # Base divergence signal weighting (asset-specific adjustments)
    div_signal = pd.Series(0.0, index=df.index)
    div_signal[bullish_obv_div] += 0.5 * (1.1 if is_sol else 0.9)
    div_signal[bearish_obv_div] -= 0.5 * (1.1 if is_sol else 0.9)
    div_signal[bullish_rsi_div] += 0.7 * (1.0 if is_eth else (0.9 if is_btc else 1.2))
    div_signal[bearish_rsi_div] -= 0.7 * (1.0 if is_eth else (0.9 if is_btc else 1.2))
    div_signal[bullish_macd_div] += 0.8 * (1.0 if is_eth else (1.1 if is_btc else 0.9))
    div_signal[bearish_macd_div] -= 0.8 * (1.0 if is_eth else (1.1 if is_btc else 0.9))

    # Momentum signal with asset-specific thresholds
    momentum_signal = pd.Series(0.0, index=df.index)
    momentum_threshold = 2.5 if is_btc else (2.0 if is_eth else 1.5)

    momentum_signal[momentum_strength > momentum_threshold] = 1.0
    momentum_signal[momentum_strength < -momentum_threshold] = -1.0
    momentum_signal[(momentum_strength > 0) & (momentum_strength <= momentum_threshold)] = 0.5
    momentum_signal[(momentum_strength < 0) & (momentum_strength >= -momentum_threshold)] = -0.5

    # Funding rate contrarian signal with asset-specific weights
    funding_weight = 1.2 if is_sol else (1.0 if is_eth else 0.8)
    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[extreme_funding_long] = -1.0 * funding_weight
    funding_signal[extreme_funding_short] = 1.0 * funding_weight
    funding_signal[funding_reversal_bull] = 0.5 * funding_weight
    funding_signal[funding_reversal_bear] = -0.5 * funding_weight

    # Combined base signal
    base_signal = div_signal + momentum_signal + funding_signal

    # 7. Adaptive thresholding based on regime

    # Adjust thresholds based on volatility regime
    low_vol_env = atr_pct < low_vol_quantile
    high_vol_env = atr_pct > high_vol_quantile

    # Base thresholds with asset-specific adjustments
    strong_zone_base = hysteresis_base * 2.4 * (0.9 if is_btc else (1.0 if is_eth else 1.1))
    moderate_zone_base = hysteresis_base * 0.9 * (0.9 if is_btc else (1.0 if is_eth else 1.1))

    # Adjust for volatility environment
    strong_zone = pd.Series(strong_zone_base, index=df.index)
    moderate_zone = pd.Series(moderate_zone_base, index=df.index)

    # Wider zones in high volatility to reduce false signals
    strong_zone[high_vol_env] = strong_zone_base * (1.5 if is_btc else (1.4 if is_eth else 1.3))
    moderate_zone[high_vol_env] = moderate_zone_base * (1.5 if is_btc else (1.4 if is_eth else 1.3))

    # Tighter zones in low volatility for responsiveness
    strong_zone[low_vol_env] = strong_zone_base * (0.7 if is_btc else (0.75 if is_eth else 0.8))
    moderate_zone[low_vol_env] = moderate_zone_base * (0.7 if is_btc else (0.75 if is_eth else 0.8))

    # Further adjustments for trending environments
    strong_zone[hurst_trending] = strong_zone * (1.2 if is_eth else (1.1 if is_btc else 1.3))
    moderate_zone[hurst_trending] = moderate_zone * (1.2 if is_eth else (1.1 if is_btc else 1.3))

    # 8. Position determination with momentum amplification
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
    position[mod_buy] = 2.0 * (1.0 if is_eth else (0.9 if is_btc else 1.1))
    position[mod_sell] = -2.0 * (1.0 if is_eth else (0.9 if is_btc else 1.1))
    position[weak_buy] = 1.0 * (1.0 if is_eth else (0.8 if is_btc else 1.2))
    position[weak_sell] = -1.0 * (1.0 if is_eth else (0.8 if is_btc else 1.2))

    # 9. Risk management adjustments

    # Reduce position size during high volatility
    vol_reduction = 1 - (atr_pct / atr_pct.rolling(50).quantile(0.9)).clip(0, 0.5)
    position = position * vol_reduction

    # Trailing volatility-based stops
    trailing_window = 24 if is_btc else (20 if is_eth else 16)
    trailing_stop_level = atr_pct.rolling(trailing_window).mean() * 2
    high_since_position = close.rolling(trailing_window).max()
    low_since_position = close.rolling(trailing_window).min()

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
    trend_boost[trending_up & (position > 0)] = 1.2 * (1.0 if is_eth else (1.1 if is_btc else 0.9))
    trend_boost[trending_down & (position < 0)] = 1.2 * (1.0 if is_eth else (1.1 if is_btc else 0.9))
    position = position * trend_boost

    # Counter-trend positions reduced
    counter_trend_reduce = pd.Series(1.0, index=df.index)
    counter_trend_reduce[trending_up & (position < 0)] = 0.7 * (1.0 if is_eth else (0.9 if is_btc else 1.1))
    counter_trend_reduce[trending_down & (position > 0)] = 0.7 * (1.0 if is_eth else (0.9 if is_btc else 1.1))
    position = position * counter_trend_reduce

    # BTC-specific long-term trend enhancement
    if is_btc:
        # Calculate 100-period EMA for BTC's macro trend
        btc_long_term_ema = close.ewm(span=100).mean()
        btc_above_long_term_ema = close > btc_long_term_ema
        btc_below_long_term_ema = close < btc_long_term_ema

        # Apply trend bias to position sizing
        trend_bias = pd.Series(1.0, index=df.index)
        # Increase position when aligned with long-term trend
        trend_bias[btc_above_long_term_ema & (position > 0)] = 1.25
        trend_bias[btc_below_long_term_ema & (position < 0)] = 1.25
        # Reduce position when counter-trend
        trend_bias[btc_above_long_term_ema & (position < 0)] = 0.75
        trend_bias[btc_below_long_term_ema & (position > 0)] = 0.75

        position = position * trend_bias

    # Additional volatility protection for SOL
    if is_sol:
        # Extra volatility protection for SOL
        extreme_vol = atr_pct > atr_pct.rolling(50).quantile(0.9)
        position[extreme_vol] = position[extreme_vol] * 0.7

        # Prevent trading against strong trends
        strong_ema_fast = close.ewm(span=5).mean()
        strong_ema_mid = close.ewm(span=15).mean()
        strong_ema_slow = close.ewm(span=35).mean()

        strong_trend_up = (strong_ema_fast > strong_ema_mid) & (strong_ema_mid > strong_ema_slow)
        strong_trend_down = (strong_ema_fast < strong_ema_mid) & (strong_ema_mid < strong_ema_slow)

        position[strong_trend_up & (position < 0)] = position[strong_trend_up & (position < 0)] * 0.3
        position[strong_trend_down & (position > 0)] = position[strong_trend_down & (position > 0)] * 0.3

        # -------------------- SOL Volatility Breakout Strategy --------------------
        # Calculate previous day's high and low (using 24-period lookback)
        prev_day_high = high.rolling(24).max().shift(1)
        prev_day_low = low.rolling(24).min().shift(1)
        # Use existing ATR from regime detection
        atr_val = atr
        atr_multiple = 1.5  # breakout multiple

        # Breakout conditions: price breaks previous day high/low with large range
        breakout_long = (close > prev_day_high) & ((high - low) > atr_multiple * atr_val)
        breakout_short = (close < prev_day_low) & ((high - low) > atr_multiple * atr_val)

        # Trend confirmation: require price above/below EMA15 and EMA5 > EMA15 for long
        ema5 = strong_ema_fast
        ema15 = strong_ema_mid
        trend_confirmed_long = (close > ema15) & (ema5 > ema15)
        trend_confirmed_short = (close < ema15) & (ema5 < ema15)

        # Apply breakout signals only during normal volatility
        breakout_condition_long = breakout_long & trend_confirmed_long & ~extreme_vol
        breakout_condition_short = breakout_short & trend_confirmed_short & ~extreme_vol

        # For long breakout
        already_long = position > 0
        position[breakout_condition_long & already_long] = position[breakout_condition_long & already_long] * 1.5
        position[breakout_condition_long & ~already_long] = 2.5

        # For short breakout
        already_short = position < 0
        position[breakout_condition_short & already_short] = position[breakout_condition_short & already_short] * 1.5
        position[breakout_condition_short & ~already_short] = -2.5

    # 10. Position smoothing to reduce turnover
    smoothing_span = 3 if is_eth else (4 if is_btc else 2)
    position = position.ewm(span=smoothing_span).mean()

    # 11. Enforce minimum holding period to reduce fees
    position_change = position.diff().abs() > 0.2
    recent_change = position_change.rolling(min_hold_period).sum() > 0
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