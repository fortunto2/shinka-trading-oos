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
    Calculate simple always-in position signal.

    Returns position target from -3.0 to +3.0 based on:
    - Price momentum
    - Volatility

    Args:
        df: DataFrame with OHLCV data

    Returns:
        Series with position targets

    ============================================================================
    EVALUATION METRICS - WHAT TO OPTIMIZE:
    ============================================================================

    PRIMARY FITNESS:
    - sharpe: Risk-adjusted returns (TARGET: > 2.0)
    - apr: Annual return % (TARGET: 100-1000%)
    - calmar: APR / MaxDD (TARGET: > 5.0, hedge fund standard)

    FEE EFFICIENCY (CRITICAL! 🚨):
    - total_fees_paid: Total commissions in $ (TARGET: < 3% of capital)
      → Gen_2 SUCCESS: ETH $640 fees (16%) but PF 1.26 = still profitable
      → Gen_3 DISASTER: 1100 trades × 0.04% = 44% capital on fees!
    - profit_factor: Gross wins / losses (MUST BE > 1.2 to cover fees!)
      → ETH PF 1.26 = survived fees ✅  |  BTC PF 0.88 = killed by fees ❌
    - total_trades: Number of round-trips (TARGET: < 500 for 3 months)
      → Gen_2: ~900 trades (borderline)  |  Gen_3: 1100 trades (too many!)
    - avg_trade_duration_hours: Longer holds = fewer fees (TARGET: 20-30h)
      → Gen_2: 9-10h avg (too short!)  |  TARGET: 20-30h
    - apr_per_trade: Return efficiency = APR / (trades/year)
      → Measures if each trade is "worth it" after fees

    TRADE QUALITY:
    - avg_trade_duration_hours: Shorter = more fees, longer = missed opportunities
    - max_consecutive_losses: Lower is better (strategy stability)
    - profit_factor: Wins/Losses ratio (> 1.5 is excellent)
    - avg_win_size_pct / avg_loss_size_pct: Positive asymmetry preferred

    POSITION BEHAVIOR (Always-in strategy):
    - long_time_pct: % time in longs (should dominate in bull market)
    - short_time_pct: % time in shorts (crash protection)
    - neutral_time_pct: % time neutral (minimize to avoid opportunity cost)
    - avg_leverage_used: Should be high (2-3x) when conviction high
    - max_leverage_time_pct: % time at max leverage (balance risk/reward)

    RISK MANAGEMENT:
    - max_drawdown_pct: Lower is better (< 20% ideal)
    - avg_drawdown_duration_hours: Faster recovery preferred
    - underwater_time_pct: % time in drawdown (< 40% ideal)

    EVOLUTION TIPS:
    1. High Sharpe + High APR = Aggressive but risk-adjusted strategy
    2. High consecutive losses = Strategy needs more robustness
    3. High neutral_time_pct = Missed opportunities, be more decisive
    4. High underwater_time_pct = Poor drawdown recovery, need better exits
    5. Low avg_leverage_used = Too conservative, not using full potential
    6. 🚨 High fees (> 5% capital) = TOO MANY TRADES! Need longer holds
       → Add hysteresis zones to avoid flip-flops
       → Example: Long when signal > 0.5, short when < -0.5 (not 0!)
    7. 🚨 Profit Factor < 1.2 = CAN'T COVER FEES! Need better win/loss
       → Increase avg win size OR decrease avg loss size
       → Cut losers faster, let winners run longer
    8. 🚨 Many trades (> 500/3mo) = Fee drag killing returns
       → Each trade costs 0.04% (entry + exit)
       → 1000 trades = 40% of capital on fees!
       → Solution: Hold signals for 20-30h minimum

    AVAILABLE DATA:
    - df['close']: Close price
    - df['high']: High price
    - df['low']: Low price
    - df['open']: Open price
    - df['volume']: Trading volume (useful for breakouts!)
    - df['funding_rate']: 8h funding rate (extreme values = sentiment)

    ============================================================================
    TOP 10 PROVEN INDICATORS (from successful crypto strategies):
    ============================================================================

    1. OBV (On-Balance Volume) - Score: 0.305 ⭐⭐⭐ BEST PREDICTOR!
       Usage: Tracks volume flow, predicts crashes before they happen
       Code:  obv = vbt.OBV.run(close, df['volume']).obv
              obv_ma = obv.rolling(20).mean()
              obv_divergence = (obv < obv_ma) & (close > close.rolling(20).mean())
       Signal: obv declining + price flat = distribution (bearish)
               obv rising + price declining = accumulation (bullish)
               obv divergence = early warning of reversal

       Volume Confirmation (CRITICAL for breakouts!):
       Code:  volume = df['volume']
              vol_ma = volume.rolling(20).mean()
              vol_surge = volume > vol_ma * 1.5  # 50% above average
              vol_dry = volume < vol_ma * 0.5    # Low volume = weak move
       Signal: Price breakout + vol_surge = REAL breakout (follow!)
               Price breakout + vol_dry = FAKE breakout (fade it!)
               Accumulation: volume rising but price sideways = coiling for move

    2. 50-Period EMA - Score: 0.303 ⭐⭐⭐
       Usage: Primary trend direction
       Code:  ema_50 = close.ewm(span=50).mean()
       Signal: price > ema_50 = bullish, price < ema_50 = bearish

    3. 20-Period EMA - Score: 0.273 ⭐⭐⭐
       Usage: Medium-term trend
       Code:  ema_20 = close.ewm(span=20).mean()
       Signal: catches intermediate reversals

    4. Bollinger Middle (20) - Score: 0.272 ⭐⭐⭐
       Usage: Dynamic mean reversion
       Code:  bb_mid = close.rolling(20).mean()
       Signal: price far from middle = exhaustion

    5. 8-Period EMA - Score: 0.254 ⭐⭐
       Usage: Fast momentum
       Code:  ema_8 = close.ewm(span=8).mean()
       Signal: captures momentum acceleration

    6. Volatility Cascade - Weight: 25% 🔥
       Usage: ATR spike detection
       Code:  atr = vbt.ATR.run(high, low, close, window=14).atr
              atr_ratio = atr / atr.rolling(50).mean()
       Signal: atr_ratio > 1.5 = panic conditions (reduce longs or short)

    7. Funding Rate Stress - Weight: 20% 💰💰💰 CRYPTO-SPECIFIC!
       Usage: Extreme funding = overleveraged positions (contrarian signal)
       Code:  funding = df['funding_rate']
              funding_ma = funding.rolling(24).mean()  # 24h average
              funding_extreme_long = funding > 0.0001   # Too many longs
              funding_extreme_short = funding < -0.0001 # Too many shorts
              funding_reversal = (funding - funding_ma).abs() > 0.00005
       Signal: HIGH positive funding = overleveraged longs → SHORT
               HIGH negative funding = overleveraged shorts → LONG
               Rapid change = position unwinding → FOLLOW THE UNWIND

       Example Strategy:
       - funding > 0.0001 and price near resistance → Short (squeeze incoming)
       - funding < -0.0001 and price near support → Long (short squeeze)
       - funding rapidly normalizing → Strong trend reversal signal

    8. Trend Exhaustion - Weight: 20% 📊
       Usage: Price extremes from MA
       Code:  distance = (close - ema_50) / ema_50
       Signal: distance > 0.15 = overbought (reduce longs)
               distance < -0.15 = oversold (reduce shorts)

    9. Multi-Timeframe Divergence - Weight: 10% 🔍
       Usage: Compare fast vs slow trends
       Code:  trend_diff = ema_8 / ema_50 - 1
       Signal: trend_diff < -0.05 = bearish divergence
               trend_diff > 0.05 = bullish divergence

    10. Dynamic Position Sizing 📏
        Usage: Scale leverage by volatility
        Code:  atr_pct = atr / close
               vol_factor = atr_pct / atr_pct.rolling(50).mean()
        Signal: High vol → reduce leverage (multiply position by 1/vol_factor)
                Low vol → increase leverage (multiply position by vol_factor)

    ============================================================================
    VECTORBT INDICATORS QUICK REFERENCE:
    ============================================================================

    import vectorbt as vbt  # Import at top of function

    # Momentum
    rsi = vbt.RSI.run(close, window=14).rsi
    macd = vbt.MACD.run(close, 12, 26, 9)  # fast_window, slow_window, signal_window
    # macd.macd, macd.signal, macd.hist

    # Trend
    ema_fast = vbt.MA.run(close, window=8, ewm=True).ma
    ema_slow = vbt.MA.run(close, window=50, ewm=True).ma

    # Volatility
    bb = vbt.BBANDS.run(close, window=20, alpha=2)
    # bb.upper, bb.middle, bb.lower
    atr = vbt.ATR.run(high, low, close, window=14).atr

    # Volume
    obv = vbt.OBV.run(close, df['volume']).obv

    ============================================================================
    EXAMPLE 1: Basic Trend + Volume + Volatility
    ============================================================================

    # 1. Trend following with EMAs
    ema_8 = close.ewm(span=8).mean()
    ema_50 = close.ewm(span=50).mean()
    trend_bullish = ema_8 > ema_50
    trend_bearish = ema_8 < ema_50

    # 2. Volatility filter
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_threshold = atr_pct.rolling(50).quantile(0.7)
    high_vol = atr_pct > vol_threshold

    # 3. Volume confirmation
    obv = vbt.OBV.run(close, df['volume']).obv
    obv_rising = obv > obv.rolling(20).mean()

    # 4. Position sizing
    position = pd.Series(0.0, index=df.index)
    position[trend_bullish & obv_rising] = 3.0   # Strong bullish
    position[trend_bullish & ~obv_rising] = 1.5  # Weak bullish
    position[trend_bearish & ~obv_rising] = -3.0 # Strong bearish
    position[trend_bearish & obv_rising] = -1.5  # Weak bearish

    # 5. Reduce leverage in high volatility
    position[high_vol] = position[high_vol] * 0.5

    # 6. Clip to range
    position = position.clip(-3.0, 3.0)

    ============================================================================
    EXAMPLE 2: Funding Rate + Volume (CRYPTO FUTURES SPECIFIC!)
    ============================================================================

    import vectorbt as vbt

    # 1. Funding rate analysis
    funding = df['funding_rate']
    funding_ma = funding.rolling(24).mean()
    funding_high = funding > 0.0001        # Overleveraged longs
    funding_low = funding < -0.0001        # Overleveraged shorts
    funding_neutral = ~funding_high & ~funding_low

    # 2. Volume surge detection
    volume = df['volume']
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5

    # 3. OBV for volume flow
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_bullish = obv > obv_ma

    # 4. Price momentum
    ema_8 = close.ewm(span=8).mean()
    ema_20 = close.ewm(span=20).mean()
    price_momentum = ema_8 / ema_20 - 1

    # 5. Combine signals
    position = pd.Series(0.0, index=df.index)

    # CONTRARIAN on extreme funding (fade the crowd)
    position[funding_high & ~obv_bullish] = -2.0  # Short when longs overleveraged
    position[funding_low & obv_bullish] = 2.0     # Long when shorts overleveraged

    # MOMENTUM when funding neutral + volume surge
    position[funding_neutral & vol_surge & (price_momentum > 0.02)] = 3.0   # Strong bullish breakout
    position[funding_neutral & vol_surge & (price_momentum < -0.02)] = -3.0 # Strong bearish breakdown

    # TREND FOLLOWING when funding neutral + obv confirms
    position[funding_neutral & ~vol_surge & obv_bullish] = 1.5   # Steady uptrend
    position[funding_neutral & ~vol_surge & ~obv_bullish] = -1.5 # Steady downtrend

    position = position.clip(-3.0, 3.0)

    ============================================================================
    EXAMPLE 3: Volume Profile Strategy
    ============================================================================

    # Detect volume patterns
    volume = df['volume']
    vol_ma = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std()

    # Volume surge = strong move
    vol_surge = volume > vol_ma + 1.5 * vol_std

    # Volume dry up = consolidation
    vol_dry = volume < vol_ma - 0.5 * vol_std

    # OBV divergence (volume disagrees with price)
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(10)) / 10
    price_slope = (close - close.shift(10)) / 10

    # Bullish divergence: price down but OBV up
    bullish_div = (price_slope < 0) & (obv_slope > 0)

    # Bearish divergence: price up but OBV down
    bearish_div = (price_slope > 0) & (obv_slope < 0)

    # Position logic
    position = pd.Series(0.0, index=df.index)
    position[vol_surge & (price_slope > 0)] = 3.0    # Breakout with volume
    position[vol_surge & (price_slope < 0)] = -3.0   # Breakdown with volume
    position[bullish_div] = 2.0                       # Hidden accumulation
    position[bearish_div] = -2.0                      # Hidden distribution
    position[vol_dry] = 0.5                          # Consolidation, minimal position

    position = position.clip(-3.0, 3.0)

    ============================================================================
    EXAMPLE 4: HYSTERESIS - Reduce Whipsaws & Fees 🎯
    ============================================================================

    # Problem: MACD crossing 0 creates constant flip-flops
    # Solution: Use ZONES instead of exact thresholds

    import vectorbt as vbt

    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist

    # WITHOUT HYSTERESIS (bad - many whipsaws):
    # position[macd_hist > 0] = 3.0
    # position[macd_hist < 0] = -3.0
    # → Crosses 0 constantly = 1000+ trades!

    # WITH HYSTERESIS (good - fewer whipsaws):
    position = pd.Series(0.0, index=df.index)

    # Strong zones (high confidence)
    strong_bull_zone = macd_hist > 10   # Above threshold
    strong_bear_zone = macd_hist < -10  # Below threshold

    # Neutral zone (low confidence - hold previous position)
    neutral_zone = (macd_hist >= -10) & (macd_hist <= 10)

    # Apply zones
    position[strong_bull_zone] = 3.0    # Strong long
    position[strong_bear_zone] = -3.0   # Strong short

    # In neutral zone: hold previous position (forward fill)
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # RESULT: Trades only when conviction is high
    # Gen_3 mistake: No hysteresis → 1100 trades
    # Better: Hysteresis → ~400 trades (60% fewer fees!)

    # ADVANCED: Multi-level hysteresis
    position = pd.Series(0.0, index=df.index)
    position[macd_hist > 20] = 3.0      # Very bullish
    position[(macd_hist > 5) & (macd_hist <= 20)] = 1.5   # Moderately bullish
    position[(macd_hist >= -5) & (macd_hist <= 5)] = np.nan  # Hold previous
    position[(macd_hist < -5) & (macd_hist >= -20)] = -1.5  # Moderately bearish
    position[macd_hist < -20] = -3.0    # Very bearish
    position = position.fillna(method='ffill').fillna(0).clip(-3.0, 3.0)

    ============================================================================
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # Core momentum indicators
    rsi = vbt.RSI.run(close, window=14).rsi
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist

    # Enhanced momentum with ROC and adaptive lookback
    # Use longer lookback for high volatility assets, shorter for low volatility
    daily_returns = close.pct_change()
    rolling_volatility = daily_returns.rolling(20).std()

    # Determine adaptive lookback period based on volatility (shorter for volatile assets)
    roc_lookback_period = pd.Series(5, index=df.index)  # Default 5-period ROC
    high_vol_condition = rolling_volatility > rolling_volatility.quantile(0.7)
    low_vol_condition = rolling_volatility < rolling_volatility.quantile(0.3)

    roc_lookback_period[high_vol_condition] = 3  # Faster response for volatile assets
    roc_lookback_period[low_vol_condition] = 8   # Slower response for stable assets

    # Calculate ROC with adaptive lookback
    price_roc = close / close.shift(roc_lookback_period) - 1

    # Trend indicators with additional confirmation
    ema_fast = vbt.MA.run(close, window=8, ewm=True).ma
    ema_mid = vbt.MA.run(close, window=21, ewm=True).ma
    ema_slow = vbt.MA.run(close, window=50, ewm=True).ma

    # Triple EMA confirmation for trend strength
    trend_up = (ema_fast > ema_mid) & (ema_mid > ema_slow)
    trend_down = (ema_fast < ema_mid) & (ema_mid < ema_slow)

    # Volatility indicator
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close

    # Enhanced volatility regime identification
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Classify volatility regimes
    low_vol_regime = vol_factor < vol_factor.quantile(0.25)
    high_vol_regime = vol_factor > vol_factor.quantile(0.75)

    # Dynamic hysteresis based on volatility regimes
    base_hysteresis = 0.003  # 0.3% base threshold
    hysteresis_multiplier = pd.Series(1.0, index=df.index)
    hysteresis_multiplier[high_vol_regime] = 1.5  # Wider bands in high vol
    hysteresis_multiplier[low_vol_regime] = 0.7   # Narrower bands in low vol
    hysteresis_band = base_hysteresis * hysteresis_multiplier

    # Enhanced trend signals with hysteresis
    ema_diff = (ema_fast - ema_mid) / close
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # Multi-factor bullish conditions
    rsi_bullish = rsi > 50
    rsi_overbought = rsi > 70
    macd_bullish = macd_hist > 0
    macd_strong_bull = macd_hist > macd_hist.rolling(20).std()
    roc_bullish = price_roc > 0
    roc_strong_bullish = price_roc > price_roc.rolling(20).std() / 2  # Half standard deviation threshold

    # Momentum exhaustion detection to avoid falling knives
    momentum_exhaustion_long = (rsi > 80) & (macd_hist.diff() < 0) & (price_roc.diff() < 0)

    # Multi-factor bearish conditions
    rsi_bearish = rsi < 50
    rsi_oversold = rsi < 30
    macd_bearish = macd_hist < 0
    macd_strong_bear = macd_hist < -macd_hist.rolling(20).std()
    roc_bearish = price_roc < 0
    roc_strong_bearish = price_roc < -price_roc.rolling(20).std() / 2

    # Momentum exhaustion for shorts
    momentum_exhaustion_short = (rsi < 20) & (macd_hist.diff() > 0) & (price_roc.diff() > 0)

    # Volume indicators with enhanced confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma

    # Adaptive volume confirmation based on volatility
    vol_ma = volume.rolling(20).mean()
    volume_multiplier = pd.Series(1.5, index=df.index)  # Default multiplier
    volume_multiplier[high_vol_regime] = 1.3  # Less strict in high vol
    volume_multiplier[low_vol_regime] = 1.7   # More strict in low vol
    vol_surge = volume > vol_ma * volume_multiplier

    # Price momentum with enhanced confirmation
    price_momentum = close.pct_change(5)

    # Funding rate analysis with temporal decay
    funding_extreme_long = pd.Series(False, index=df.index)
    funding_extreme_short = pd.Series(False, index=df.index)

    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()

        # Use dynamic thresholds for extreme funding
        funding_extreme_long = funding > (funding_ma + 1.5 * funding_std)
        funding_extreme_short = funding < (funding_ma - 1.5 * funding_std)

        # Add temporal decay to funding signals (older signals are less relevant)
        funding_age_decay = pd.Series(1.0, index=df.index)
        # Decrease the impact of funding signals older than 12 periods
        for i in range(1, min(13, len(df))):
            funding_extreme_long.iloc[-i] *= (1 - i/15)  # Linear decay
            funding_extreme_short.iloc[-i] *= (1 - i/15)

    # Initialize position with risk parity scaling based on recent volatility
    recent_volatility = vol_factor.rolling(10).mean()  # Recent volatility measure
    # Inverse volatility weighting - higher weight for lower volatility
    volatility_weight = 1 / (recent_volatility + 1e-8)  # Adding epsilon to avoid division by zero
    normalized_vol_weight = volatility_weight / volatility_weight.rolling(50).mean()

    # Cap the volatility weight between 0.5 and 2.0 to prevent extreme positions
    capped_vol_weight = normalized_vol_weight.clip(0.5, 2.0)

    position = pd.Series(0.0, index=df.index)

    # Strong bullish signals (3x leverage) - multiple confirmations required with exhaustion check
    strong_bullish_signal = (
        strong_bull &
        rsi_bullish &
        macd_bullish &
        obv_rising &
        vol_surge &
        roc_bullish &
        (price_momentum > 0) &
        ~momentum_exhaustion_long  # Avoid exhausted momentum
    )
    position[strong_bullish_signal] = MAX_LEVERAGE * capped_vol_weight[strong_bullish_signal]

    # Very strong bullish signals with additional momentum confirmation
    very_strong_bullish = (
        strong_bullish_signal &
        rsi_overbought &
        macd_strong_bull &
        roc_strong_bullish &
        (price_momentum > price_momentum.rolling(20).std()) &
        ~momentum_exhaustion_long
    )
    position[very_strong_bullish] = MAX_LEVERAGE * capped_vol_weight[very_strong_bullish]  # Maintain max leverage with volatility adjustment

    # Moderate bullish signals (2x leverage)
    moderate_bullish = (
        strong_bull &
        (rsi_bullish | macd_bullish | roc_bullish) &
        (~vol_surge | ~obv_rising)  # Weaker volume confirmation
    ) & (~strong_bullish_signal) & (~very_strong_bullish)  # Exclude already captured strong signals
    position[moderate_bullish] = 2.0 * capped_vol_weight[moderate_bullish]

    # Strong bearish signals (-3x leverage) with exhaustion check
    strong_bearish_signal = (
        strong_bear &
        rsi_bearish &
        macd_bearish &
        obv_falling &
        vol_surge &
        roc_bearish &
        (price_momentum < 0) &
        ~momentum_exhaustion_short
    )
    position[strong_bearish_signal] = -MAX_LEVERAGE * capped_vol_weight[strong_bearish_signal]

    # Very strong bearish signals (-3x leverage) with additional momentum confirmation
    very_strong_bearish = (
        strong_bearish_signal &
        rsi_oversold &
        macd_strong_bear &
        roc_strong_bearish &
        (price_momentum < -price_momentum.rolling(20).std()) &
        ~momentum_exhaustion_short
    )
    position[very_strong_bearish] = -MAX_LEVERAGE * capped_vol_weight[very_strong_bearish]  # Maintain max leverage with volatility adjustment

    # Moderate bearish signals (-2x leverage)
    moderate_bearish = (
        strong_bear &
        (rsi_bearish | macd_bearish | roc_bearish) &
        (~vol_surge | ~obv_falling)  # Weaker volume confirmation
    ) & (~strong_bearish_signal) & (~very_strong_bearish)  # Exclude already captured strong signals
    position[moderate_bearish] = -2.0 * capped_vol_weight[moderate_bearish]

    # Contrarian signals from funding rates (reduced leverage for safety) combined with momentum exhaustion
    funding_contrarian_short = funding_extreme_long & (rsi > 60) & macd_bearish & momentum_exhaustion_long
    position[funding_contrarian_short & (position >= 0)] = -1.5 * capped_vol_weight[funding_contrarian_short & (position >= 0)]  # Reduce long exposure

    funding_contrarian_long = funding_extreme_short & (rsi < 40) & macd_bullish & momentum_exhaustion_short
    position[funding_contrarian_long & (position <= 0)] = 1.5 * capped_vol_weight[funding_contrarian_long & (position <= 0)]  # Reduce short exposure

    # In neutral zone: hold previous position to reduce whipsaws, but with volatility adjustment
    neutral_positions = neutral_zone & (position == 0)
    position[neutral_positions] = np.nan
    # Forward fill but with volatility-weighted adjustment
    prev_positions = position.fillna(method='ffill')
    position[neutral_zone] = prev_positions[neutral_zone] * capped_vol_weight[neutral_zone]
    position = position.fillna(0)

    # Dynamic leverage adjustment based on volatility regime
    # Reduce leverage when volatility is extremely high
    extreme_high_vol = vol_factor > vol_factor.quantile(0.95)  # Stricter threshold
    position[extreme_high_vol] = position[extreme_high_vol] * 0.5  # More aggressive reduction

    # Ensure we're not completely neutral - default to trend when uncertain but with volatility consideration
    zero_positions = (position == 0)
    up_trend_default = (ema_fast > ema_mid) & zero_positions
    down_trend_default = (ema_fast < ema_mid) & zero_positions
    position[up_trend_default] = 1.0 * capped_vol_weight[up_trend_default]  # Mild long with volatility adjustment
    position[down_trend_default] = -1.0 * capped_vol_weight[down_trend_default]  # Mild short with volatility adjustment

    # Final clipping to ensure leverage limits
    position = position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)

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