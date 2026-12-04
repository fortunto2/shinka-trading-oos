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
    Calculate momentum-driven position signal with volatility-adjusted parameters.
    
    Features:
    1. Composite momentum scoring (RSI, MACD, price slope)
    2. Volume confirmation via OBV slope
    3. ADX trend strength filter
    4. Volatility-based position sizing
    5. Dynamic hysteresis bands
    6. Asset-specific parameter optimization
    
    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Calculate volatility profile for asset-specific parameters
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()
    
    # Set asset-specific parameters
    if avg_atr_pct < 0.02:  # BTC
        rsi_window = 14
        macd_fast = 12
        macd_slow = 26
        adx_threshold = 22
        momentum_window = 20
        min_hold_period = 18
        hysteresis_base = 0.4
    elif avg_atr_pct < 0.03:  # ETH
        rsi_window = 12
        macd_fast = 10
        macd_slow = 22
        adx_threshold = 20
        momentum_window = 18
        min_hold_period = 15
        hysteresis_base = 0.35
    else:  # SOL
        rsi_window = 10
        macd_fast = 8
        macd_slow = 18
        adx_threshold = 18
        momentum_window = 15
        min_hold_period = 12
        hysteresis_base = 0.3

    # 2. Composite momentum scoring
    # RSI momentum
    rsi = vbt.RSI.run(close, window=rsi_window).rsi
    rsi_z = (rsi - rsi.rolling(50).mean()) / rsi.rolling(50).std().replace(0, 1)
    
    # MACD momentum
    macd = vbt.MACD.run(close, macd_fast, macd_slow, 9)
    macd_hist_z = (macd.hist - macd.hist.rolling(50).mean()) / macd.hist.rolling(50).std().replace(0, 1)
    
    # Price slope momentum
    price_slope = close.pct_change().rolling(momentum_window).mean()
    price_slope_z = (price_slope - price_slope.rolling(50).mean()) / price_slope.rolling(50).std().replace(0, 1)
    
    # Composite momentum score
    momentum_score = (rsi_z * 0.4 + macd_hist_z * 0.4 + price_slope_z * 0.2)
    
    # 3. Volume confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(20)
    obv_z = (obv_slope - obv_slope.rolling(50).mean()) / obv_slope.rolling(50).std().replace(0, 1)
    volume_confirm = obv_z.clip(-2, 2) / 2  # Scale to -1 to 1 range
    
    # 4. Trend strength (ADX)
    adx = vbt.ADX.run(high, low, close, window=14).adx
    trend_strength = (adx > adx_threshold).astype(float)
    
    # 5. Funding rate analysis
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    extreme_funding = funding_rate.abs() > (funding_ma.abs() + 2 * funding_std)
    funding_signal = -np.sign(funding_rate) * extreme_funding.astype(float) * 0.5
    
    # 6. Combined signal
    raw_signal = momentum_score + volume_confirm + funding_signal
    raw_signal = raw_signal.ewm(span=5).mean()  # Smoothing
    
    # 7. Dynamic hysteresis bands
    vol_factor = atr_pct / atr_pct.rolling(50).median()
    adaptive_threshold = hysteresis_base * vol_factor.clip(0.7, 1.3)
    
    # 8. Position determination
    position = pd.Series(0.0, index=df.index)
    
    # Apply trend strength filter
    valid_signal = raw_signal.copy()
    valid_signal[trend_strength < 0.5] *= 0.5  # Reduce signal strength in weak trends
    
    # Position assignment with hysteresis
    strong_buy = valid_signal > (adaptive_threshold * 1.5)
    strong_sell = valid_signal < -(adaptive_threshold * 1.5)
    mod_buy = (valid_signal > adaptive_threshold) & ~strong_buy
    mod_sell = (valid_signal < -adaptive_threshold) & ~strong_sell
    
    position[strong_buy] = 3.0
    position[strong_sell] = -3.0
    position[mod_buy] = 2.0
    position[mod_sell] = -2.0
    
    # Neutral zone holds previous position
    neutral = (valid_signal.between(-adaptive_threshold, adaptive_threshold))
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)
    
    # 9. Volatility-based position sizing
    vol_scaling = 1 - (atr_pct / atr_pct.rolling(50).quantile(0.9)).clip(0, 0.5)
    position = position * vol_scaling
    
    # 10. SOL-specific enhancements
    if avg_atr_pct >= 0.03:  # SOL
        # Extra protection during high volatility
        extreme_vol = atr_pct > atr_pct.rolling(50).quantile(0.9)
        position[extreme_vol] = position[extreme_vol] * 0.7
        
        # Trend following boost
        ema_fast = close.ewm(span=8).mean()
        ema_slow = close.ewm(span=21).mean()
        strong_trend = (ema_fast > ema_slow * 1.02) | (ema_fast < ema_slow * 0.98)
        position[strong_trend] = position[strong_trend] * 1.2
    
    # 11. Minimum holding period
    position_change = position.diff().abs() > 0.1
    hold_mask = position_change.rolling(min_hold_period).sum() > 0
    position = position.where(hold_mask, position.shift(1))
    
    # Final smoothing and clipping
    position = position.ewm(span=3).mean()
    return position.clip(-3.0, 3.0)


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