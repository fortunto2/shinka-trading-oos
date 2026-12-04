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
import vectorbt as vbt

    # ... (get close, high, low, volume)

    # Calculate indicators
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()
    rsi = vbt.RSI.run(close, window=14).rsi
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()

    # Volume surge
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5

    # ATR for volatility and dynamic hysteresis
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    # Dynamic hysteresis band: base 0.3% + scaled by ATR (so when vol is high, band is wider)
    hysteresis_band = 0.003 + 0.002 * (atr_pct / atr_pct.rolling(50).mean())

    # Trend direction with hysteresis
    ema_diff = (ema_fast - ema_slow) / close
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_trend = ~strong_bull & ~strong_bear

    # Confirmations (for the direction of the trend)
    # For bullish: we require the indicators to be bullish
    # For bearish: we require the indicators to be bearish
    # But note: if we are in a strong_bull, then we look for bullish confirmations.
    # However, if we are in strong_bull but the indicators are bearish, then we have fewer confirmations.

    # Let's define the confirmation conditions independently of the trend?
    # Actually, we want to know: in a strong_bull trend, how many confirmations do we have?
    bullish_rsi = rsi > 50
    bullish_macd = macd_hist > 0
    bullish_obv = obv > obv_ma

    bearish_rsi = rsi < 50
    bearish_macd = macd_hist < 0
    bearish_obv = obv < obv_ma

    # Now, for strong_bull and strong_bear, we count the number of confirmations that agree.
    # For strong_bull: we want bullish confirmations -> each of the three (rsi, macd, obv) being bullish counts as 1.
    # For strong_bear: we want bearish confirmations.

    # Initialize confirmation count
    confirmation_count = pd.Series(0, index=close.index)

    # In strong_bull, we count bullish confirmations
    confirmation_count[strong_bull] = (bullish_rsi[strong_bull].astype(int) + 
                                      bullish_macd[strong_bull].astype(int) + 
                                      bullish_obv[strong_bull].astype(int))

    # In strong_bear, we count bearish confirmations
    confirmation_count[strong_bear] = (bearish_rsi[strong_bear].astype(int) + 
                                      bearish_macd[strong_bear].astype(int) + 
                                      bearish_obv[strong_bear].astype(int))

    # Now, assign base leverage based on confirmation_count and trend strength
    position = pd.Series(0.0, index=close.index)

    # For strong_bull:
    position[strong_bull] = confirmation_count[strong_bull].map({
        3: 3.0,
        2: 2.0,
        1: 1.0,
        0: 0.5   # even if no confirmation, we take 0.5x long
    })

    # For strong_bear:
    position[strong_bear] = confirmation_count[strong_bear].map({
        3: -3.0,
        2: -2.0,
        1: -1.0,
        0: -0.5
    })

    # For neutral_trend, we hold the previous position? But we don't want to be neutral.
    # Instead, we can use the previous position, but we have to fill na at the beginning.
    # But note: the above mapping does not cover neutral_trend -> so position[neutral_trend] remains 0.
    # We can then fill with previous, but we want to avoid whipsaws. We can do:
    position[neutral_trend] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # However, if the trend is neutral, we might not want to hold a strong position. 
    # Alternatively, we can use a different approach for neutral_trend: use the overall trend (without hysteresis) with reduced leverage?
    # But the above already sets neutral_trend to the last known position. We can leave it for now.

    # Funding rate adjustments
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        extreme_long = funding > 0.0001
        extreme_short = funding < -0.0001

        # When funding is extremely positive (overleveraged longs), it's dangerous to be long -> reduce long exposure
        # and consider shorting if we are not long? But we have a position signal already.
        # We'll reduce the position if it's long and funding extreme long
        position[extreme_long & (position > 0)] *= 0.5
        # Also, if we are short, we might want to increase? But that could be risky. Alternatively, we can add a short bias?
        # We'll not add a bias, just reduce the opposing position.

        position[extreme_short & (position < 0)] *= 0.5

        # Additionally, if funding is extreme and we are in a neutral trend, we can take a contrarian position?
        # But we are always in, so we can set a contrarian position only when neutral_trend and extreme funding?
        # However, we already have a position from the trend. We'll leave it.

    # Volatility adjustment
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    high_vol = vol_factor > 1.5
    position[high_vol] = position[high_vol] * 0.7

    # Exhaustion: RSI extremes
    overbought = rsi > 70
    oversold = rsi < 30

    # Reduce long positions when overbought
    position[overbought & (position > 0)] *= 0.7
    # Reduce short positions when oversold
    position[oversold & (position < 0)] *= 0.7

    # Finally, clip to [-3,3]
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