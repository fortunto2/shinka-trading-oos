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
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # Calculate core technical indicators
    rsi = vbt.RSI.run(close, window=14).rsi
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_line = macd.macd
    macd_signal = macd.signal
    macd_hist = macd.hist
    
    # Trend identification using EMA
    ema_fast = vbt.MA.run(close, window=8, ewm=True).ma
    ema_medium = vbt.MA.run(close, window=20, ewm=True).ma
    ema_slow = vbt.MA.run(close, window=50, ewm=True).ma
    
    # Volatility measures
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # Volume indicators
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_trend = obv > obv_ma
    
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5
    
    # Asset classification based on volatility characteristics
    daily_returns = close.pct_change()
    rolling_volatility = daily_returns.rolling(20).std()
    
    btc_vol_threshold = 0.015
    sol_vol_threshold = 0.035
    
    is_btc = rolling_volatility < btc_vol_threshold
    is_sol = rolling_volatility > sol_vol_threshold
    
    # Asset-specific parameters
    rsi_period_mult = pd.Series(1.0, index=df.index)
    rsi_period_mult[is_btc] = 1.2  # BTC needs longer RSI period
    rsi_period_mult[is_sol] = 0.8  # SOL needs shorter RSI period
    
    # Adaptive divergence detection parameters based on asset type
    div_threshold_mult = pd.Series(1.0, index=df.index)
    div_threshold_mult[is_btc] = 1.2
    div_threshold_mult[is_sol] = 0.8
    
    # Detect price trend using medium-term EMA
    price_trend_up = ema_medium > ema_medium.shift(5)
    price_trend_down = ema_medium < ema_medium.shift(5)
    
    # Detect momentum trend using RSI and MACD
    rsi_trend_up = rsi > rsi.shift(5)
    rsi_trend_down = rsi < rsi.shift(5)
    
    macd_trend_up = macd_hist > macd_hist.shift(5)
    macd_trend_down = macd_hist < macd_hist.shift(5)
    
    # Identify regular divergences
    # Bullish divergence: price making lower lows but momentum making higher lows
    bullish_div_condition = (
        (close < close.shift(5)) & 
        ((rsi > rsi.shift(5)) | (macd_hist > macd_hist.shift(5)))
    )
    
    # Bearish divergence: price making higher highs but momentum making lower highs
    bearish_div_condition = (
        (close > close.shift(5)) & 
        ((rsi < rsi.shift(5)) | (macd_hist < macd_hist.shift(5)))
    )
    
    # Identify hidden divergences
    # Hidden bullish: price making higher lows but momentum making even higher lows
    hidden_bullish_div = (
        (close > close.shift(5)) & (close < close.shift(1)) & 
        ((rsi > rsi.shift(1)) & (rsi > rsi.shift(5)))
    )
    
    # Hidden bearish: price making lower highs but momentum making even lower lows
    hidden_bearish_div = (
        (close < close.shift(5)) & (close > close.shift(1)) & 
        ((rsi < rsi.shift(1)) & (rsi < rsi.shift(5)))
    )
    
    # Enhanced divergence signals with confirmation
    strong_bullish_div = (
        bullish_div_condition & 
        (rsi < 40) &  # Only consider when not overbought
        vol_surge & 
        obv_trend
    )
    
    strong_bearish_div = (
        bearish_div_condition & 
        (rsi > 60) &  # Only consider when not oversold
        vol_surge & 
        (~obv_trend)
    )
    
    # Momentum exhaustion signals
    rsi_overbought = rsi > (70 * div_threshold_mult)
    rsi_oversold = rsi < (30 * div_threshold_mult)
    
    macd_exhausted_bull = (macd_hist > 0) & (macd_hist < macd_hist.shift(3)) & (macd_hist.shift(3) > macd_hist.shift(6))
    macd_exhausted_bear = (macd_hist < 0) & (macd_hist > macd_hist.shift(3)) & (macd_hist.shift(3) < macd_hist.shift(6))
    
    # Initialize position array
    position = pd.Series(0.0, index=df.index)
    
    # Strong reversal signals from divergence (highest conviction)
    position[strong_bullish_div] = MAX_LEVERAGE
    position[strong_bearish_div] = -MAX_LEVERAGE
    
    # Hidden divergence signals (medium conviction)
    position[hidden_bullish_div & (position == 0)] = MAX_LEVERAGE * 0.8
    position[hidden_bearish_div & (position == 0)] = -MAX_LEVERAGE * 0.8
    
    # Momentum exhaustion signals with trend confirmation (lower conviction)
    exhaustion_long = macd_exhausted_bear & price_trend_up & (rsi < 50)
    exhaustion_short = macd_exhausted_bull & price_trend_down & (rsi > 50)
    
    position[exhaustion_long & (position == 0)] = MAX_LEVERAGE * 0.6
    position[exhaustion_short & (position == 0)] = -MAX_LEVERAGE * 0.6
    
    # Trend following when no divergence/momentum signals (lowest conviction)
    trend_long = (ema_fast > ema_slow) & (ema_medium > ema_slow) & (rsi > 50)
    trend_short = (ema_fast < ema_slow) & (ema_medium < ema_slow) & (rsi < 50)
    
    position[trend_long & (position == 0)] = MAX_LEVERAGE * 0.4
    position[trend_short & (position == 0)] = -MAX_LEVERAGE * 0.4
    
    # Funding rate analysis for contrarian signals (if available)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_mean = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        
        extreme_long = funding > (funding_mean + 1.5 * funding_std)
        extreme_short = funding < (funding_mean - 1.5 * funding_std)
        
        # Only act on funding extremes when there's also momentum confirmation
        position[extreme_long & (rsi > 65) & (position > 0)] *= 0.5  # Reduce long exposure
        position[extreme_long & (rsi < 40) & (position <= 0)] = -MAX_LEVERAGE * 0.7  # Consider shorting
        
        position[extreme_short & (rsi < 35) & (position < 0)] *= 0.5  # Reduce short exposure
        position[extreme_short & (rsi > 60) & (position >= 0)] = MAX_LEVERAGE * 0.7  # Consider longing
    
    # Dynamic leverage adjustment based on volatility
    high_vol = vol_factor > vol_factor.quantile(0.85)
    low_vol = vol_factor < vol_factor.quantile(0.15)
    
    # Reduce leverage in high volatility
    position[high_vol] = position[high_vol] * 0.7
    
    # Increase leverage slightly in low volatility for strong signals
    strong_signals = (position.abs() > MAX_LEVERAGE * 0.6)
    position[low_vol & strong_signals] = np.sign(position[low_vol & strong_signals]) * MAX_LEVERAGE
    
    # Additional risk management: reduce exposure when overextended
    distance_from_ema = (close - ema_slow) / ema_slow
    
    # Dynamic thresholds based on asset type and volatility
    overbought_threshold = pd.Series(0.08, index=df.index)
    overbought_threshold[is_btc] = 0.06
    overbought_threshold[is_sol] = 0.12
    overbought_threshold = overbought_threshold * vol_factor.clip(0.5, 2.0)
    
    oversold_threshold = pd.Series(-0.08, index=df.index)
    oversold_threshold[is_btc] = -0.06
    oversold_threshold[is_sol] = -0.12
    oversold_threshold = oversold_threshold * vol_factor.clip(0.5, 2.0)
    
    overbought = distance_from_ema > overbought_threshold
    oversold = distance_from_ema < oversold_threshold
    
    # Reduce long positions when overbought
    position[overbought & (position > 0)] *= 0.6
    # Reduce short positions when oversold
    position[oversold & (position < 0)] *= 0.6
    
    # Hysteresis implementation to reduce whipsaws
    prev_position = position.shift(1).fillna(0)
    
    # If current position is 0 but previous was strong, maintain reduced position
    zero_to_weak = (position == 0) & (prev_position.abs() > MAX_LEVERAGE * 0.5)
    position[zero_to_weak] = prev_position[zero_to_weak] * 0.3
    
    # Forward fill small gaps in strong signals to extend holding period
    strong_signal_mask = position.abs() >= MAX_LEVERAGE * 0.7
    gap_fill_mask = (position.abs() < MAX_LEVERAGE * 0.3) & (prev_position.abs() >= MAX_LEVERAGE * 0.7)
    
    # Fill forward for up to 3 periods
    for _ in range(3):
        position[gap_fill_mask & (position == 0)] = prev_position[gap_fill_mask & (position == 0)]
    
    # Ensure we're not completely neutral - default to trend direction with minimal position
    still_zero = (position == 0)
    position[still_zero & (ema_fast > ema_slow)] = MAX_LEVERAGE * 0.2
    position[still_zero & (ema_fast < ema_slow)] = -MAX_LEVERAGE * 0.2
    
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