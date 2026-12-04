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

    # Asset-specific hysteresis multipliers
    # BTC: Tighter hysteresis (0.8x) to catch trends earlier in less volatile market
    # ETH: Standard hysteresis (1.0x)
    # SOL: Wider hysteresis (1.2x) to avoid whipsaws in more volatile market
    hysteresis_multiplier = pd.Series(1.0, index=df.index)
    hysteresis_multiplier[is_btc] = 0.8
    hysteresis_multiplier[is_eth] = 1.0
    hysteresis_multiplier[is_sol] = 1.2

    # Volume confirmation thresholds
    # BTC: Stronger volume confirmation needed (1.7x MA) due to higher liquidity
    # ETH: Standard volume confirmation (1.5x MA)
    # SOL: Weaker volume confirmation needed (1.3x MA) due to lower liquidity
    volume_confirmation_factor = pd.Series(1.5, index=df.index)
    volume_confirmation_factor[is_btc] = 1.7
    volume_confirmation_factor[is_eth] = 1.5
    volume_confirmation_factor[is_sol] = 1.3

    # Core trend following with EMA crossover
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()

    # Trend direction
    trend_up = ema_fast > ema_slow
    trend_down = ema_fast < ema_slow

    # Volume analysis - more significant volume threshold
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * volume_confirmation_factor  # Asset-specific volume surge threshold

    # OBV for volume flow confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma

    # Price momentum for additional confirmation
    price_momentum = close.pct_change(5)

    # Calculate volatility for adaptive hysteresis and position sizing
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close

    # Calculate RSI for additional momentum confirmation
    rsi = vbt.RSI.run(close, window=14).rsi

    # Asset-specific RSI thresholds for signal confirmation
    # BTC: Tighter thresholds due to lower volatility
    # ETH: Very tight thresholds to capture strong trending behavior
    # SOL: Wider thresholds due to higher volatility
    rsi_bull_threshold = pd.Series(55, index=df.index)
    rsi_bull_threshold[is_btc] = 53
    rsi_bull_threshold[is_eth] = 52
    rsi_bull_threshold[is_sol] = 58

    rsi_bear_threshold = pd.Series(45, index=df.index)
    rsi_bear_threshold[is_btc] = 47
    rsi_bear_threshold[is_eth] = 48
    rsi_bear_threshold[is_sol] = 42

    # Calculate current volatility relative to historical average
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Hysteresis implementation to reduce whipsaws with adaptive band
    # Calculate the difference between fast and slow EMA
    ema_diff = (ema_fast - ema_slow) / close
    # Base hysteresis band scaled by volatility (0.3% base)
    hysteresis_band = 0.003 * vol_factor * hysteresis_multiplier

    # Define strong trend zones
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # Initialize position
    position = pd.Series(0.0, index=df.index)

    # Strong bullish signals with multiple confirmations
    strong_bullish_signal = strong_bull & vol_surge & obv_rising & (price_momentum > 0)
    # Add RSI confirmation to strong bullish signals
    strong_bullish_signal_rsi = strong_bullish_signal & (rsi > rsi_bull_threshold)
    position[strong_bullish_signal] = MAX_LEVERAGE
    position[strong_bullish_signal_rsi] = MAX_LEVERAGE

    # Strong bearish signals with multiple confirmations
    strong_bearish_signal = strong_bear & vol_surge & obv_falling & (price_momentum < 0)
    # Add RSI confirmation to strong bearish signals
    strong_bearish_signal_rsi = strong_bearish_signal & (rsi < rsi_bear_threshold)
    position[strong_bearish_signal] = -MAX_LEVERAGE
    position[strong_bearish_signal_rsi] = -MAX_LEVERAGE

    # Moderate signals with partial confirmation
    moderate_bullish = strong_bull & (~vol_surge | ~obv_rising)
    moderate_bearish = strong_bear & (~vol_surge | ~obv_falling)
    position[moderate_bullish] = MAX_LEVERAGE * 0.7  # 2.1x
    position[moderate_bearish] = -MAX_LEVERAGE * 0.7  # -2.1x
    # Add RSI confirmation to moderate bullish signals
    position[moderate_bullish & (rsi > rsi_bull_threshold)] = MAX_LEVERAGE * 0.7
    # Add RSI confirmation to moderate bearish signals
    position[moderate_bearish & (rsi < rsi_bear_threshold)] = -MAX_LEVERAGE * 0.7

    # In neutral zone: hold previous position to reduce whipsaws
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # Funding rate analysis for contrarian signals (if available)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Calculate funding rate volatility
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        # Use standard deviations for extreme thresholds (2 SD)
        extreme_long = funding > (funding_ma + 2 * funding_std)
        extreme_short = funding < (funding_ma - 2 * funding_std)

        # ETH-specific funding rate thresholds (more sensitive)
        eth_extreme_long = funding > (funding_ma + 1.8 * funding_std) & is_eth
        eth_extreme_short = funding < (funding_ma - 1.8 * funding_std) & is_eth

        # Contrarian: short when funding is extremely positive (overleveraged longs)
        position[extreme_long & (position > 0)] *= 0.5  # Reduce long exposure
        position[extreme_long & (position <= 0)] = -MAX_LEVERAGE * 0.7  # Consider shorting
        # More aggressive ETH contrarian signals
        position[eth_extreme_long & (position > 0)] *= 0.4  # Stronger reduction for ETH
        position[eth_extreme_long & (position <= 0)] = -MAX_LEVERAGE * 0.8  # Stronger short for ETH

        # Contrarian: long when funding is extremely negative (overleveraged shorts)
        position[extreme_short & (position < 0)] *= 0.5  # Reduce short exposure
        position[extreme_short & (position >= 0)] = MAX_LEVERAGE * 0.7  # Consider longing
        # More aggressive ETH contrarian signals
        position[eth_extreme_short & (position < 0)] *= 0.4  # Stronger reduction for ETH
        position[eth_extreme_short & (position >= 0)] = MAX_LEVERAGE * 0.8  # Stronger long for ETH

    # Reduce leverage when volatility is high
    high_vol = vol_factor > 1.5
    position[high_vol] = position[high_vol] * 0.7

    # Additional risk management: reduce position during strong trends that might be exhausted
    # Look for price far from moving averages as potential exhaustion
    distance_from_ema = (close - ema_slow) / ema_slow

    # Enhanced trend strength measurement using EMA slope
    ema_fast_slope = (ema_fast - ema_fast.shift(5)) / 5
    strong_trend = ema_fast_slope.abs() > (ema_fast_slope.abs().rolling(20).mean() * 1.2)

    # Asset-specific overbought/oversold thresholds
    # BTC: Tighter thresholds (8%) due to lower volatility
    # ETH: Standard thresholds (10%)
    # SOL: Wider thresholds (15%) due to higher volatility
    overbought_threshold = pd.Series(0.1, index=df.index)
    overbought_threshold[is_btc] = 0.08
    overbought_threshold[is_eth] = 0.10
    overbought_threshold[is_sol] = 0.15

    oversold_threshold = pd.Series(-0.1, index=df.index)
    oversold_threshold[is_btc] = -0.08
    oversold_threshold[is_eth] = -0.10
    oversold_threshold[is_sol] = -0.15

    overbought = distance_from_ema > overbought_threshold
    oversold = distance_from_ema < oversold_threshold

    # Reduce long positions when overbought
    # Less reduction for strong trends
    position[overbought & (position > 0) & strong_trend] *= 0.85
    position[overbought & (position > 0) & ~strong_trend] *= 0.6
    # Reduce short positions when oversold
    # Less reduction for strong trends
    position[oversold & (position < 0) & strong_trend] *= 0.85
    position[oversold & (position < 0) & ~strong_trend] *= 0.6

    # Ensure we don't stay neutral too often - default to trend direction when uncertain
    # But only apply this logic where position is still 0
    zero_position = (position == 0)
    # Stronger trend signals get higher default positions
    position[zero_position & trend_up & strong_trend] = MAX_LEVERAGE * 0.7  # Stronger mild long
    position[zero_position & trend_down & strong_trend] = -MAX_LEVERAGE * 0.7  # Stronger mild short
    position[zero_position & trend_up & ~strong_trend] = MAX_LEVERAGE * 0.4  # Weaker mild long
    position[zero_position & trend_down & ~strong_trend] = -MAX_LEVERAGE * 0.4  # Weaker mild short

    # Clip to range (safety)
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