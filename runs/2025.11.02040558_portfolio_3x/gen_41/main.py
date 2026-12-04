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
    Calculate multi-factor momentum confirmation position signal.

    This strategy focuses on:
    1. Weighted evidence combination from multiple factors
    2. Momentum confirmation using MACD, RSI, and EMA filters
    3. Volume flow analysis with OBV divergences
    4. Funding rate extremes indicating overleveraged positions
    5. Adaptive hysteresis zones based on volatility and momentum
    6. Confidence-based position sizing

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # Calculate asset volatility profile to determine appropriate parameters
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
        obv_slope_period = 45
        min_price_move = 0.025
        funding_std_factor = 2.0
        hysteresis_base = 0.6
        rsi_window = 14
        macd_fast, macd_slow, macd_signal = 12, 26, 9
    elif is_eth:
        # ETH parameters (medium volatility)
        obv_slope_period = 30
        min_price_move = 0.02
        funding_std_factor = 2.5
        hysteresis_base = 0.5
        rsi_window = 10
        macd_fast, macd_slow, macd_signal = 8, 21, 5
    else:  # SOL
        # SOL parameters (more volatile, needs more responsive signals)
        obv_slope_period = 20
        min_price_move = 0.015
        funding_std_factor = 3.0
        hysteresis_base = 0.4
        rsi_window = 8
        macd_fast, macd_slow, macd_signal = 6, 18, 4

    # 1. Enhanced Volume Flow Analysis using OBV with divergence confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=12).mean()

    # Price slope for comparison
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=12).mean()

    # Enhanced divergence signals with price move requirement
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close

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

    # 2. Funding Rate Analysis with enhanced thresholds
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()

    # Use asset-specific standard deviation factors for more accurate signals
    funding_extreme_long = funding_rate > (funding_ma + funding_std_factor * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - funding_std_factor * funding_std)

    # Funding rate trend reversal signal with momentum confirmation
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma) & (close < close.ewm(span=20).mean())
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma) & (close > close.ewm(span=20).mean())

    # 3. Enhanced Momentum Analysis with multiple confirmations
    # RSI for momentum exhaustion
    rsi = vbt.RSI.run(close, window=rsi_window).rsi
    rsi_overbought = rsi > 70
    rsi_oversold = rsi < 30
    rsi_bullish = (rsi > 50) & (rsi < 70)
    rsi_bearish = (rsi < 50) & (rsi > 30)

    # MACD for trend confirmation
    macd = vbt.MACD.run(close, macd_fast, macd_slow, macd_signal)
    macd_histogram = macd.hist
    macd_bullish = macd_histogram > 0
    macd_bearish = macd_histogram < 0
    macd_histogram_increasing = macd_histogram > macd_histogram.shift(1)
    macd_histogram_decreasing = macd_histogram < macd_histogram.shift(1)

    # EMA crossovers with slope confirmation
    ema_fast = close.ewm(span=8 if not is_btc else 12).mean()
    ema_slow = close.ewm(span=21 if not is_btc else 50).mean()
    ema_bullish = (ema_fast > ema_slow) & (ema_fast > ema_fast.shift(1))
    ema_bearish = (ema_fast < ema_slow) & (ema_fast < ema_fast.shift(1))

    # Momentum strength calculation
    momentum_strength = abs(ema_fast / ema_slow - 1)

    # 4. Volatility Filter with adaptive thresholds
    atr_norm = atr / close
    vol_threshold_low = atr_norm.rolling(50).quantile(0.25)
    vol_threshold_high = atr_norm.rolling(50).quantile(0.75)
    low_vol = atr_norm < vol_threshold_low
    high_vol = atr_norm > vol_threshold_high
    normal_vol = ~low_vol & ~high_vol

    # 5. Weighted Evidence Combination
    # Calculate individual signal strengths with weights
    obv_evidence = pd.Series(0.0, index=df.index)
    obv_evidence[bullish_div] = 1.2
    obv_evidence[bearish_div] = -1.2

    funding_evidence = pd.Series(0.0, index=df.index)
    funding_evidence[funding_extreme_long] = -1.8
    funding_evidence[funding_extreme_short] = 1.8
    funding_evidence[funding_reversal_bull] = 0.6
    funding_evidence[funding_reversal_bear] = -0.6

    momentum_evidence = pd.Series(0.0, index=df.index)
    # Strong momentum confirmations
    momentum_evidence[rsi_oversold & macd_bullish & ema_bullish] = 2.0
    momentum_evidence[rsi_overbought & macd_bearish & ema_bearish] = -2.0
    # Moderate momentum confirmations
    momentum_evidence[rsi_bullish & macd_bullish] = 1.0
    momentum_evidence[rsi_bearish & macd_bearish] = -1.0
    momentum_evidence[ema_bullish] = 0.5
    momentum_evidence[ema_bearish] = -0.5

    # Volume confirmation multiplier
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > (vol_ma * 1.6)
    vol_weak = volume < (vol_ma * 0.6)

    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.4
    vol_multiplier[vol_weak] = 0.6

    # Combine all evidence with confidence scoring
    raw_signal = obv_evidence + funding_evidence + momentum_evidence

    # Confidence-based signal strength
    signal_confidence = pd.Series(0.0, index=df.index)
    signal_confidence[raw_signal.abs() >= 2.0] = 1.0  # High confidence
    signal_confidence[(raw_signal.abs() >= 1.0) & (raw_signal.abs() < 2.0)] = 0.7  # Medium confidence
    signal_confidence[raw_signal.abs() < 1.0] = 0.3  # Low confidence

    # 6. Adaptive Hysteresis with Volatility Adjustment
    # Dynamic thresholds based on volatility regime
    base_strong_threshold = hysteresis_base * 1.8
    base_mod_threshold = hysteresis_base

    # Adjust thresholds based on volatility
    strong_threshold = pd.Series(base_strong_threshold, index=df.index)
    mod_threshold = pd.Series(base_mod_threshold, index=df.index)

    # Wider bands in high volatility
    strong_threshold[high_vol] = base_strong_threshold * 1.3
    mod_threshold[high_vol] = base_mod_threshold * 1.3

    # Tighter bands in low volatility
    strong_threshold[low_vol] = base_strong_threshold * 0.8
    mod_threshold[low_vol] = base_mod_threshold * 0.8

    # 7. Position Generation with Multi-tier Sizing
    position = pd.Series(0.0, index=df.index)

    # Strong signals (high confidence + strong evidence)
    strong_buy = (raw_signal > strong_threshold) & (signal_confidence >= 0.7)
    strong_sell = (raw_signal < -strong_threshold) & (signal_confidence >= 0.7)

    # Moderate signals (medium confidence)
    mod_buy = (raw_signal > mod_threshold) & (raw_signal <= strong_threshold) & (signal_confidence >= 0.5)
    mod_sell = (raw_signal < -mod_threshold) & (raw_signal >= -strong_threshold) & (signal_confidence >= 0.5)

    # Weak signals (low confidence or weak evidence)
    weak_buy = (raw_signal > 0) & (raw_signal <= mod_threshold) & (signal_confidence < 0.7)
    weak_sell = (raw_signal < 0) & (raw_signal >= -mod_threshold) & (signal_confidence < 0.7)

    # Neutral zone
    neutral = (raw_signal.abs() <= mod_threshold * 0.5)

    # Position sizing based on confidence and evidence strength
    position[strong_buy] = 3.0
    position[strong_sell] = -3.0
    position[mod_buy] = 2.0
    position[mod_sell] = -2.0
    position[weak_buy] = 1.0
    position[weak_sell] = -1.0

    # In neutral zone, hold previous position to reduce whipsaws
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)

    # 8. Risk Management Adjustments
    # Apply volume multiplier
    position = position * vol_multiplier

    # Reduce leverage in high volatility with smoother transition
    vol_reduction = 1 - (atr_norm / atr_norm.rolling(50).quantile(0.9)).clip(0, 0.5)
    position = position * vol_reduction

    # Apply momentum-based leverage scaling
    momentum_factor = 1 + (momentum_strength / momentum_strength.rolling(30).std()).clip(0, 1)
    position = position * momentum_factor

    # Additional protection for SOL during extreme volatility
    if is_sol:
        extreme_vol = atr_norm > atr_norm.rolling(50).quantile(0.9)
        position[extreme_vol] = position[extreme_vol] * 0.7

    # 9. Position Smoothing and Holding Period Enforcement
    # Smooth position transitions to reduce trading frequency
    position = position.ewm(span=2).mean()

    # Enforce minimum holding period based on asset volatility
    min_hold_period = 24 if is_btc else (18 if is_eth else 12)
    position_changed = position.diff().abs() > 0.2
    hold_mask = position_changed.rolling(min_hold_period).sum() > 0
    position = position.where(hold_mask, position.shift(1))

    # Exception for strong reversals
    strong_reversal = raw_signal.abs() > (strong_threshold * 1.2)
    position = position.where(hold_mask | strong_reversal, position.shift(1))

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