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

    # Asset-specific parameter detection
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        hysteresis_band = 0.003  # 0.3% band (tighter for liquid BTC)
        trend_window = 50
        vol_window = 25
        exhaustion_threshold = 0.10
        min_hold_periods = 12  # 12 hours minimum hold
    elif avg_price > 1000:  # ETH
        hysteresis_band = 0.004  # 0.4% band
        trend_window = 40
        vol_window = 20
        exhaustion_threshold = 0.12
        min_hold_periods = 14  # 14 hours minimum hold
    else:  # SOL
        hysteresis_band = 0.006  # 0.6% band (wider for volatile SOL)
        trend_window = 30
        vol_window = 15
        exhaustion_threshold = 0.15
        min_hold_periods = 16  # 16 hours minimum hold

    # 1. CORE TREND: EMA crossover with adaptive hysteresis
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    ema_trend = close.ewm(span=trend_window).mean()  # Primary trend

    # Hysteresis with percentage-based band (proper cross-asset comparison)
    ema_diff = (ema_fast - ema_slow) / close  # Percentage difference
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # 2. MOMENTUM SCORING SYSTEM (0-3 points)
    # RSI momentum
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bullish = (rsi > 50) & (rsi < 70)
    rsi_bearish = (rsi < 50) & (rsi > 30)

    # MACD momentum
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_bullish = macd.hist > 0
    macd_bearish = macd.hist < 0

    # Volume momentum (OBV)
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(vol_window).mean()
    vol_bullish = obv > obv_ma
    vol_bearish = obv < obv_ma

    # Calculate momentum scores
    bull_score = rsi_bullish.astype(int) + macd_bullish.astype(int) + vol_bullish.astype(int)
    bear_score = rsi_bearish.astype(int) + macd_bearish.astype(int) + vol_bearish.astype(int)

    # 3. POSITION LOGIC: Momentum-based sizing
    position = pd.Series(0.0, index=df.index)

    # Minimum hold time filter to prevent flip-flops (critical for fee efficiency)
    # Only take signals that persist for minimum duration
    strong_bull_persistent = strong_bull.rolling(min_hold_periods).sum() == min_hold_periods
    strong_bear_persistent = strong_bear.rolling(min_hold_periods).sum() == min_hold_periods

    # Bullish positions (0-3 points  0-3x leverage)
    position[strong_bull_persistent] = np.clip(bull_score[strong_bull_persistent] * MAX_LEVERAGE/3, 0, MAX_LEVERAGE)

    # Bearish positions (0-3 points  0-3x leverage)
    position[strong_bear_persistent] = -np.clip(bear_score[strong_bear_persistent] * MAX_LEVERAGE/3, 0, MAX_LEVERAGE)

    # Hold previous position during neutral zones (prevents whipsaws)
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # 4. FUNDING RATE DOMINANT SIGNAL (if available)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()

        # Asset-specific extreme funding thresholds (from Gen 6 winning strategy)
        if avg_price > 10000:  # BTC
            funding_threshold = 0.00008
        elif avg_price > 1000:  # ETH
            funding_threshold = 0.0001
        else:  # SOL
            funding_threshold = 0.00015

        funding_extreme_long = funding > funding_threshold
        funding_extreme_short = funding < -funding_threshold

        # Contrarian positioning (reduces rather than overrides)
        # Only reduce when funding extreme aligns with position
        position[funding_extreme_long & (position > 0)] *= 0.5  # Reduce longs
        position[funding_extreme_short & (position < 0)] *= 0.5  # Reduce shorts

        # Only initiate contrarian positions when trend confidence is low
        trend_confidence = bull_score + bear_score
        position[funding_extreme_long & (trend_confidence < 2) & (position <= 0)] = -MAX_LEVERAGE * 0.7
        position[funding_extreme_short & (trend_confidence < 2) & (position >= 0)] = MAX_LEVERAGE * 0.7

    # 5. VOLATILITY SCALING: Normalized ATR adjustment
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Gradual scaling: 1.0x at normal vol, 0.7x at 2x vol
    vol_scale = 1.0 / np.sqrt(np.maximum(vol_factor, 1.0))
    position = position * vol_scale

    # 6. TREND EXHAUSTION: Asset-specific thresholds
    distance_from_trend = (close - ema_trend) / ema_trend
    overbought = distance_from_trend > exhaustion_threshold
    oversold = distance_from_trend < -exhaustion_threshold

    position[overbought & (position > 0)] *= 0.6  # Reduce longs
    position[oversold & (position < 0)] *= 0.6    # Reduce shorts

    # 7. NEUTRAL ZONE HANDLING: Forward-fill with decay
    position[neutral_zone] = np.nan
    position = position.ffill().fillna(0) * 0.8  # 20% decay in neutral

    # 8. PRIMARY TREND ALIGNMENT (when no strong signal)
    trend_bull = close > ema_trend
    trend_bear = close < ema_trend
    position[(position == 0) & trend_bull] = MAX_LEVERAGE * 0.5
    position[(position == 0) & trend_bear] = -MAX_LEVERAGE * 0.5

    return position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)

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

        # Ensure datetime index for resample() operations
        # (In case LLM tries to use multi-timeframe analysis)
        if 'datetime' in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            df = df.copy()
            df['datetime'] = pd.to_datetime(df['datetime'])
            df.set_index('datetime', inplace=True)

        # Calculate position targets
        position_target = calculate_simple_signals(df)

        # Capital allocation for this asset
        weight = CAPITAL_ALLOCATION[asset_name]
        init_cash = 10000.0 * weight

        # Create orders DataFrame: target position at each bar
        # Use TargetPercent to maintain continuous position
        orders = position_target / MAX_LEVERAGE  # Convert to percentage (e.g., 3.0 → 1.0 = 100%)

        # Realistic trading costs (60% limit orders, 40% market orders)
        #
        # FEES (maker/taker mix):
        # - Maker (limit): 0.02%
        # - Taker (market): 0.05%
        # - Weighted: 0.60*0.02% + 0.40*0.05% = 0.032%
        #
        # SLIPPAGE (asset-specific):
        # - BTC: 0.60*0.005% + 0.40*0.03% = 0.015% (highest liquidity)
        # - ETH: 0.60*0.01% + 0.40*0.05% = 0.026% (medium liquidity)
        # - SOL: 0.60*0.02% + 0.40*0.08% = 0.044% (lower liquidity)

        weighted_fee = 0.00032  # 0.032% (60% maker, 40% taker)

        slippage_map = {
            'BTC': 0.00015,
            'ETH': 0.00026,
            'SOL': 0.00044,
        }
        asset_slippage = slippage_map.get(asset_name, 0.0003)

        # Run backtest
        portfolio = vbt.Portfolio.from_orders(
            close=df['close'],
            size=orders,
            size_type='targetpercent',
            fees=weighted_fee,
            slippage=asset_slippage,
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