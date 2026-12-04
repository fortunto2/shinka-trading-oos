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
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # Calculate rolling volatility to determine asset-specific parameters
    daily_returns = close.pct_change()
    rolling_volatility = daily_returns.rolling(20).std()

    # Set volatility thresholds for asset classification
    btc_vol_threshold = 0.012  # BTC typically has lower volatility
    eth_vol_threshold = 0.025  # ETH medium volatility
    sol_vol_threshold = 0.035  # SOL typically has higher volatility

    is_btc = rolling_volatility < btc_vol_threshold
    is_eth = (rolling_volatility >= btc_vol_threshold) & (rolling_volatility <= sol_vol_threshold)
    is_sol = rolling_volatility > sol_vol_threshold

    # Asset-specific parameters
    # Hysteresis multipliers
    hysteresis_multiplier = pd.Series(1.0, index=df.index)
    hysteresis_multiplier[is_btc] = 0.8   # Tighter hysteresis for BTC
    hysteresis_multiplier[is_eth] = 1.0   # Standard hysteresis for ETH
    hysteresis_multiplier[is_sol] = 1.3   # Wider hysteresis for SOL

    # Volume confirmation factors
    volume_confirmation_factor = pd.Series(1.5, index=df.index)
    volume_confirmation_factor[is_btc] = 1.7   # Stricter for BTC
    volume_confirmation_factor[is_eth] = 1.5   # Standard for ETH
    volume_confirmation_factor[is_sol] = 1.3   # More lenient for SOL

    # RSI thresholds
    rsi_overbought_threshold = pd.Series(70, index=df.index)
    rsi_overbought_threshold[is_btc] = 72
    rsi_overbought_threshold[is_eth] = 70
    rsi_overbought_threshold[is_sol] = 75

    rsi_oversold_threshold = pd.Series(30, index=df.index)
    rsi_oversold_threshold[is_btc] = 28
    rsi_oversold_threshold[is_eth] = 30
    rsi_oversold_threshold[is_sol] = 25

    # Overbought/oversold thresholds for trend exhaustion
    overbought_threshold = pd.Series(0.1, index=df.index)
    overbought_threshold[is_btc] = 0.08
    overbought_threshold[is_eth] = 0.10
    overbought_threshold[is_sol] = 0.15

    oversold_threshold = pd.Series(-0.1, index=df.index)
    oversold_threshold[is_btc] = -0.08
    oversold_threshold[is_eth] = -0.10
    oversold_threshold[is_sol] = -0.15

    # Core indicators
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean()

    # Trend direction
    trend_up = ema_fast > ema_slow
    trend_down = ema_fast < ema_slow

    # Volume analysis
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * volume_confirmation_factor

    # OBV for volume flow confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma

    # Price momentum
    price_momentum = close.pct_change(5)

    # RSI calculation
    rsi = vbt.RSI.run(close, window=14).rsi

    # RSI signals
    rsi_bullish = rsi > 50
    rsi_bearish = rsi < 50
    rsi_overbought = rsi > rsi_overbought_threshold
    rsi_oversold = rsi < rsi_oversold_threshold

    # MACD for momentum
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist
    macd_signal = macd.signal

    # MACD histogram analysis
    hist_expanding = macd_hist.diff() > 0
    hist_shrinking = macd_hist.diff() < 0

    # Volatility indicators
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Volatility regimes (quintiles)
    low_vol_regime = vol_factor < vol_factor.quantile(0.2)
    med_vol_regime = (vol_factor >= vol_factor.quantile(0.2)) & (vol_factor < vol_factor.quantile(0.8))
    high_vol_regime = vol_factor >= vol_factor.quantile(0.8)

    # Adaptive hysteresis bands based on volatility quintiles
    base_hysteresis = 0.003
    hysteresis_band = base_hysteresis * hysteresis_multiplier * vol_factor

    # Multi-tier hysteresis bands
    tier1_band = hysteresis_band * 0.5
    tier2_band = hysteresis_band
    tier3_band = hysteresis_band * 2.0

    # Enhanced trend signals with multi-tier hysteresis
    ema_diff = (ema_fast - ema_slow) / close
    very_strong_bull = ema_diff > tier3_band
    strong_bull = (ema_diff > tier2_band) & (ema_diff <= tier3_band)
    moderate_bull = (ema_diff > tier1_band) & (ema_diff <= tier2_band)
    neutral_zone = (ema_diff >= -tier1_band) & (ema_diff <= tier1_band)
    moderate_bear = (ema_diff < -tier1_band) & (ema_diff >= -tier2_band)
    strong_bear = (ema_diff < -tier2_band) & (ema_diff >= -tier3_band)
    very_strong_bear = ema_diff < -tier3_band

    # Signal scoring system (0-10 scale)
    signal_score = pd.Series(0.0, index=df.index)

    # Trend direction points (max 2)
    signal_score[very_strong_bull] += 2.0
    signal_score[strong_bull] += 1.5
    signal_score[moderate_bull] += 1.0
    signal_score[moderate_bear] += 1.0
    signal_score[strong_bear] += 1.5
    signal_score[very_strong_bear] += 2.0

    # Momentum confirmation points (max 2)
    signal_score[(rsi_bullish & hist_expanding & (macd_hist > 0))] += 1.0
    signal_score[(rsi_bullish & hist_expanding & (macd_hist > macd_hist.rolling(10).mean()))] += 1.0
    signal_score[(rsi_bearish & hist_expanding & (macd_hist < 0))] += 1.0
    signal_score[(rsi_bearish & hist_expanding & (macd_hist < macd_hist.rolling(10).mean()))] += 1.0

    # Volume confirmation points (max 2)
    signal_score[vol_surge & obv_rising] += 1.0
    signal_score[vol_surge & obv_rising & price_momentum > 0] += 1.0
    signal_score[vol_surge & obv_falling] += 1.0
    signal_score[vol_surge & obv_falling & price_momentum < 0] += 1.0

    # RSI condition points (max 2)
    signal_score[rsi_overbought & trend_up] += 1.0  # Trend continuation
    signal_score[rsi_oversold & trend_down] += 1.0  # Trend continuation
    signal_score[rsi_oversold & trend_up] += 1.0    # Reversal signal
    signal_score[rsi_overbought & trend_down] += 1.0 # Reversal signal

    # MACD histogram expansion points (max 2)
    signal_score[hist_expanding & (macd_hist > 0) & trend_up] += 1.0
    signal_score[hist_expanding & (macd_hist < 0) & trend_down] += 1.0
    signal_score[hist_shrinking & (macd_hist > 0) & trend_down] += 1.0  # Warning sign
    signal_score[hist_shrinking & (macd_hist < 0) & trend_up] += 1.0    # Warning sign

    # Map score to position strength with enhanced leverage scaling
    position = pd.Series(0.0, index=df.index)

    # Bullish positions
    position[signal_score >= 8] = MAX_LEVERAGE           # Very strong signal
    position[(signal_score >= 6) & (signal_score < 8)] = MAX_LEVERAGE * 0.8
    position[(signal_score >= 4) & (signal_score < 6)] = MAX_LEVERAGE * 0.6
    position[(signal_score >= 2) & (signal_score < 4)] = MAX_LEVERAGE * 0.4
    position[(signal_score > 0) & (signal_score < 2)] = MAX_LEVERAGE * 0.2

    # Bearish positions
    position[signal_score <= -8] = -MAX_LEVERAGE         # Very strong signal
    position[(signal_score <= -6) & (signal_score > -8)] = -MAX_LEVERAGE * 0.8
    position[(signal_score <= -4) & (signal_score > -6)] = -MAX_LEVERAGE * 0.6
    position[(signal_score <= -2) & (signal_score > -4)] = -MAX_LEVERAGE * 0.4
    position[(signal_score < 0) & (signal_score > -2)] = -MAX_LEVERAGE * 0.2

    # Funding rate contrarian signals with enhanced logic
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        extreme_long = funding > (funding_ma + 2 * funding_std)
        extreme_short = funding < (funding_ma - 2 * funding_std)

        # Enhanced contrarian logic with momentum confirmation
        contrarian_short = extreme_long & rsi_overbought & (price_momentum < 0)
        contrarian_long = extreme_short & rsi_oversold & (price_momentum > 0)

        # Apply contrarian signals with appropriate sizing
        position[contrarian_short & (position > 0)] = position[contrarian_short & (position > 0)] * 0.5  # Reduce long
        position[contrarian_short & (position <= 0)] = -MAX_LEVERAGE * 0.7  # Short

        position[contrarian_long & (position < 0)] = position[contrarian_long & (position < 0)] * 0.5   # Reduce short
        position[contrarian_long & (position >= 0)] = MAX_LEVERAGE * 0.7   # Long

    # Dynamic leverage adjustment based on volatility regime
    position[high_vol_regime] = position[high_vol_regime] * 0.6   # Reduce in high vol
    position[low_vol_regime & (signal_score.abs() >= 4)] = position[low_vol_regime & (signal_score.abs() >= 4)] * 1.2  # Boost in low vol

    # Trend exhaustion management
    distance_from_ema = (close - ema_50) / ema_50
    overbought = distance_from_ema > overbought_threshold
    oversold = distance_from_ema < oversold_threshold

    # Reduce positions when overbought/oversold, but preserve contrarian signals
    overbought_reduce = overbought & (position > 0) & ~contrarian_short
    oversold_reduce = oversold & (position < 0) & ~contrarian_long

    position[overbought_reduce] = position[overbought_reduce] * 0.7
    position[oversold_reduce] = position[oversold_reduce] * 0.7

    # Holding period management to reduce fees
    # Forward fill positions but allow changes for strong signals
    position_ffilled = position.fillna(method='ffill')
    
    # Allow position changes only for strong signals (score >= 6 or <= -6) or after minimum holding period
    strong_signal = (signal_score.abs() >= 6)
    position_change_allowed = strong_signal | (position.ffill(limit=6).notna() & position.ffill(limit=6).diff().abs() > 0.1)
    
    # Apply forward fill with conditions
    final_position = pd.Series(0.0, index=df.index)
    final_position.iloc[0] = position.iloc[0]
    
    for i in range(1, len(position)):
        if position_change_allowed.iloc[i] or pd.isna(final_position.iloc[i-1]):
            final_position.iloc[i] = position.iloc[i]
        else:
            final_position.iloc[i] = final_position.iloc[i-1]

    # Ensure we're not completely neutral - default to trend direction when uncertain
    neutral_mask = (final_position.abs() < 0.1) & ~neutral_zone
    final_position[neutral_mask & trend_up] = MAX_LEVERAGE * 0.3
    final_position[neutral_mask & trend_down] = -MAX_LEVERAGE * 0.3

    # Final clipping to ensure leverage limits
    final_position = final_position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)

    return final_position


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