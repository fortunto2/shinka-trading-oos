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
        # BTC parameters (less volatile, but need more responsive signals)
        obv_slope_period = 30  # Reduced from 40 for better responsiveness
        rsi_window = 14  # Reduced from 16 for tighter signals
        macd_fast = 12  # Reduced from 14 for faster signals
        macd_slow = 26  # Reduced from 30 for faster signals
        min_price_move = 0.02  # Reduced from 0.025 to capture smaller moves
        hysteresis_base = 0.45  # Reduced from 0.5 for tighter zones
        min_hold_period = 16  # Reduced from 24 for more trading opportunities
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
        # SOL parameters (more volatile, needs more selective signals)
        obv_slope_period = 30  # Increased from 25 to filter out noise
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
    vol_reduction = 1 - (atr_pct / atr_pct.rolling(50).quantile(0.9)).clip(0, 0.4)  # Reduced clip from 0.5 to 0.4 for BTC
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
    # Increased BTC trend boost to capture more momentum
    trend_boost[trending_up & (position > 0) & is_btc] = 1.35
    trend_boost[trending_down & (position < 0) & is_btc] = 1.35
    position = position * trend_boost

    # Counter-trend positions reduced
    counter_trend_reduce = pd.Series(1.0, index=df.index)
    counter_trend_reduce[trending_up & (position < 0)] = 0.7 * (1.0 if is_eth else (0.9 if is_btc else 1.1))
    counter_trend_reduce[trending_down & (position > 0)] = 0.7 * (1.0 if is_eth else (0.9 if is_btc else 1.1))
    position = position * counter_trend_reduce

    # Additional volatility protection for SOL
    if is_sol:
        # Extra volatility protection for SOL
        extreme_vol = atr_pct > atr_pct.rolling(50).quantile(0.9)
        position[extreme_vol] = position[extreme_vol] * 0.5  # Increased reduction from 0.7 to 0.5

        # Volatility breakout strategy for SOL - only trade during clear trend formations
        # Calculate ATR-based momentum strength
        atr_ma = atr_pct.rolling(20).mean()
        atr_std = atr_pct.rolling(20).std()
        volatility_breakout = atr_pct > (atr_ma + 1.5 * atr_std)

        # Calculate trend strength using price distance from EMA
        ema_50 = close.ewm(span=50).mean()
        trend_strength = (close - ema_50).abs() / ema_50

        # Only trade when volatility breakout AND strong trend formation
        valid_breakout = volatility_breakout & (trend_strength > 0.05)

        # Reduce position size during consolidation periods
        consolidation = ~valid_breakout
        position[consolidation] = position[consolidation] * 0.4

        # Prevent trading against strong trends
        strong_ema_fast = close.ewm(span=10).mean()  # Increased from 5 to reduce noise
        strong_ema_mid = close.ewm(span=30).mean()   # Increased from 15
        strong_ema_slow = close.ewm(span=60).mean()  # Increased from 35

        strong_trend_up = (strong_ema_fast > strong_ema_mid) & (strong_ema_mid > strong_ema_slow)
        strong_trend_down = (strong_ema_fast < strong_ema_mid) & (strong_ema_mid < strong_ema_slow)

        # More aggressive position reduction against strong trends
        position[strong_trend_up & (position < 0)] = position[strong_trend_up & (position < 0)] * 0.1
        position[strong_trend_down & (position > 0)] = position[strong_trend_down & (position > 0)] * 0.1

    # 10. Position smoothing to reduce turnover
    smoothing_span = 3 if is_eth else (3 if is_btc else 2)  # Reduced from 4 to 3 for BTC
    position = position.ewm(span=smoothing_span).mean()

    # 11. Enhanced minimum holding period with asset-specific adjustments
    # SOL gets longer minimum hold period to reduce fee drag
    sol_min_hold = 24 if is_sol else min_hold_period

    position_change = position.diff().abs() > 0.2
    recent_change = position_change.rolling(sol_min_hold).sum() > 0
    position = position.where(recent_change, position.shift(1))

    # Special case: allow immediate reversal for strong volatility breakout signals in SOL
    if is_sol:
        # Detect strong volatility breakouts
        atr_ma = atr_pct.rolling(20).mean()
        atr_std = atr_pct.rolling(20).std()
        strong_vol_breakout = atr_pct > (atr_ma + 2.0 * atr_std)

        # Allow immediate position changes during strong volatility breakouts
        position = position.where(recent_change | strong_vol_breakout, position.shift(1))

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