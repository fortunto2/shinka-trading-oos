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
    Calculate multi-timeframe adaptive position signal with enhanced divergence analysis.

    This strategy combines:
    1. Multi-timeframe trend analysis using 8, 21, 50, and 100-period EMAs
    2. Weighted divergence scoring system (OBV, RSI, MACD)
    3. Volume-weighted momentum confirmation
    4. Dynamic volatility regime detection
    5. Asset-specific parameter optimization
    6. Funding rate contrarian signals with price confirmation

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
        # BTC parameters (less volatile, needs longer-term signals)
        obv_slope_period = 45
        rsi_window = 18
        macd_fast = 16
        macd_slow = 34
        min_price_move = 0.025
        hysteresis_base = 0.55
        min_hold_period = 28
        funding_std_mult = 3.2
        momentum_smoothing = 12
    elif is_eth:
        # ETH parameters (medium volatility)
        obv_slope_period = 35
        rsi_window = 14
        macd_fast = 12
        macd_slow = 26
        min_price_move = 0.02
        hysteresis_base = 0.4
        min_hold_period = 20
        funding_std_mult = 2.8
        momentum_smoothing = 10
    else:  # SOL
        # SOL parameters (more volatile, needs responsive signals)
        obv_slope_period = 20
        rsi_window = 10
        macd_fast = 8
        macd_slow = 20
        min_price_move = 0.015
        hysteresis_base = 0.25
        min_hold_period = 10
        funding_std_mult = 2.4
        momentum_smoothing = 8

    # 2. Multi-timeframe trend analysis
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()
    ema_100 = close.ewm(span=100).mean()

    # Multi-timeframe trend confirmation
    trend_8_21 = ema_8 / ema_21
    trend_21_50 = ema_21 / ema_50
    trend_50_100 = ema_50 / ema_100

    # Trend strength scoring (normalized to -1 to 1)
    trend_score_8_21 = (trend_8_21 - 1) * 50
    trend_score_21_50 = (trend_21_50 - 1) * 50
    trend_score_50_100 = (trend_50_100 - 1) * 50

    # Combined trend score with weighting (more weight to shorter term for responsiveness)
    trend_score = (trend_score_8_21 * 0.5 + trend_score_21_50 * 0.3 + trend_score_50_100 * 0.2).clip(-3, 3)

    # 3. Enhanced divergence analysis with scoring system

    # OBV divergence with scoring
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period

    # Price range for valid divergence requirement
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close
    valid_divergence = price_range > min_price_move

    # OBV divergence score (-1 to 1)
    obv_div_score = pd.Series(0.0, index=df.index)
    bullish_obv = (obv_slope > 0) & (price_slope < 0) & valid_divergence
    bearish_obv = (obv_slope < 0) & (price_slope > 0) & valid_divergence
    obv_div_score[bullish_obv] = 1.0
    obv_div_score[bearish_obv] = -1.0

    # RSI divergence with scoring
    rsi = vbt.RSI.run(close, window=rsi_window).rsi
    rsi_slope = (rsi - rsi.shift(rsi_window)) / rsi_window
    rsi_price_slope = (close - close.shift(rsi_window)) / rsi_window

    # RSI divergence score (-1 to 1)
    rsi_div_score = pd.Series(0.0, index=df.index)
    bullish_rsi = (rsi_slope > 0) & (rsi < 30) & (rsi_price_slope < 0) & valid_divergence
    bearish_rsi = (rsi_slope < 0) & (rsi > 70) & (rsi_price_slope > 0) & valid_divergence
    rsi_div_score[bullish_rsi] = 1.0
    rsi_div_score[bearish_rsi] = -1.0

    # MACD divergence with scoring
    macd_obj = vbt.MACD.run(close, macd_fast, macd_slow, 9)
    macd_hist = macd_obj.hist
    macd_slope = (macd_hist - macd_hist.shift(9)) / 9
    macd_price_slope = (close - close.shift(9)) / 9

    # MACD divergence score (-1 to 1)
    macd_div_score = pd.Series(0.0, index=df.index)
    bullish_macd = (macd_slope > 0) & (macd_hist < 0) & (macd_price_slope < 0) & valid_divergence
    bearish_macd = (macd_slope < 0) & (macd_hist > 0) & (macd_price_slope > 0) & valid_divergence
    macd_div_score[bullish_macd] = 1.0
    macd_div_score[bearish_macd] = -1.0

    # Combined divergence score with weighting
    div_score = (obv_div_score * 0.3 + rsi_div_score * 0.4 + macd_div_score * 0.3).clip(-1, 1)

    # 4. Volume-weighted momentum confirmation
    price_returns = close.pct_change()
    momentum_raw = price_returns.rolling(momentum_smoothing).mean()

    # Volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_confirmation = (volume > vol_ma * 1.2).astype(float)
    vol_weak = (volume < vol_ma * 0.8).astype(float)

    # Momentum score with volume weighting (-1 to 1)
    momentum_score = pd.Series(0.0, index=df.index)
    momentum_score[momentum_raw > 0] = 1.0
    momentum_score[momentum_raw < 0] = -1.0
    momentum_score = momentum_score * (0.7 + vol_confirmation * 0.3 - vol_weak * 0.2).clip(0.5, 1.0)

    # 5. Enhanced funding rate analysis
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()

    # Funding rate contrarian score (-1 to 1)
    funding_score = pd.Series(0.0, index=df.index)
    extreme_funding_long = funding_rate > (funding_ma + funding_std_mult * funding_std)
    extreme_funding_short = funding_rate < (funding_ma - funding_std_mult * funding_std)

    # Funding trend reversal with price confirmation
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma) & (close < ema_21)
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma) & (close > ema_21)

    funding_score[extreme_funding_long] = -1.0
    funding_score[extreme_funding_short] = 1.0
    funding_score[funding_reversal_bull] = 0.5
    funding_score[funding_reversal_bear] = -0.5

    # 6. Dynamic volatility regime detection
    # Volatility percentile ranking
    vol_percentile = atr_pct.rolling(100).rank(pct=True)
    low_vol = vol_percentile < 0.3
    high_vol = vol_percentile > 0.7

    # Volatility regime adjustment factor
    vol_regime_factor = pd.Series(1.0, index=df.index)
    vol_regime_factor[high_vol] = 0.8  # Reduce leverage in high volatility
    vol_regime_factor[low_vol] = 1.2   # Increase leverage in low volatility

    # 7. Composite signal generation with adaptive weighting
    # Asset-specific weighting adjustments
    div_weight = 0.35 * (1.0 if is_eth else (0.9 if is_btc else 1.1))
    trend_weight = 0.35 * (1.0 if is_eth else (1.1 if is_btc else 0.9))
    momentum_weight = 0.2 * (1.0 if is_eth else (0.9 if is_btc else 1.0))
    funding_weight = 0.1 * (1.0 if is_eth else (1.1 if is_btc else 0.9))

    # Combined signal with dynamic weighting
    base_signal = (
        div_score * div_weight +
        trend_score * trend_weight +
        momentum_score * momentum_weight +
        funding_score * funding_weight
    ).clip(-3, 3)

    # 8. Adaptive thresholding based on volatility regime
    vol_adjusted_hysteresis = hysteresis_base * (0.8 + vol_percentile * 0.4)  # Range: 0.8*hysteresis to 1.2*hysteresis

    # Position determination with dynamic thresholds
    position = pd.Series(0.0, index=df.index)

    strong_buy = base_signal > (vol_adjusted_hysteresis * 2.2)
    mod_buy = (base_signal > vol_adjusted_hysteresis) & (base_signal <= (vol_adjusted_hysteresis * 2.2))
    mod_sell = (base_signal < -vol_adjusted_hysteresis) & (base_signal >= -(vol_adjusted_hysteresis * 2.2))
    strong_sell = base_signal < -(vol_adjusted_hysteresis * 2.2)

    # Asset-specific leverage adjustments
    max_leverage_adj = 3.0 * (1.0 if is_eth else (0.95 if is_btc else 1.05))

    position[strong_buy] = max_leverage_adj
    position[mod_buy] = max_leverage_adj * 0.67
    position[mod_sell] = -max_leverage_adj * 0.67
    position[strong_sell] = -max_leverage_adj

    # In neutral zone, hold previous position to reduce whipsaws
    neutral = (base_signal >= -vol_adjusted_hysteresis) & (base_signal <= vol_adjusted_hysteresis)
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)

    # 9. Risk management adjustments

    # Apply volatility regime factor
    position = position * vol_regime_factor

    # Trend alignment boost
    trend_aligned = pd.Series(1.0, index=df.index)
    # Boost positions aligned with major trend
    major_trend_up = (ema_8 > ema_21) & (ema_21 > ema_50)
    major_trend_down = (ema_8 < ema_21) & (ema_21 < ema_50)
    trend_aligned[(major_trend_up) & (position > 0)] = 1.2
    trend_aligned[(major_trend_down) & (position < 0)] = 1.2
    # Reduce counter-trend positions
    trend_aligned[(major_trend_up) & (position < 0)] = 0.7
    trend_aligned[(major_trend_down) & (position > 0)] = 0.7
    position = position * trend_aligned

    # BTC-specific long-term trend enhancement
    if is_btc:
        # Align with 100-period EMA for BTC
        btc_long_trend_up = close > ema_100
        btc_long_trend_down = close < ema_100

        btc_trend_bias = pd.Series(1.0, index=df.index)
        btc_trend_bias[btc_long_trend_up & (position > 0)] = 1.3
        btc_trend_bias[btc_long_trend_down & (position < 0)] = 1.3
        btc_trend_bias[btc_long_trend_up & (position < 0)] = 0.6
        btc_trend_bias[btc_long_trend_down & (position > 0)] = 0.6
        position = position * btc_trend_bias

    # SOL-specific volatility protection
    if is_sol:
        # Extra protection in extreme volatility
        extreme_vol = atr_pct > atr_pct.rolling(50).quantile(0.95)
        position[extreme_vol & (position.abs() > 1.0)] = position[extreme_vol & (position.abs() > 1.0)] * 0.6

    # 10. Position smoothing and minimum holding period
    # Smoothing to reduce turnover
    position = position.ewm(span=3).mean()

    # Enforce minimum holding period to reduce fees
    position_change = position.diff().abs() > 0.25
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