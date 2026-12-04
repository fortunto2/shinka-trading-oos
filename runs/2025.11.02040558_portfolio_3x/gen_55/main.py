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

    # Core momentum indicators
    rsi = vbt.RSI.run(close, window=14).rsi
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist

    # Trend indicators
    ema_fast = vbt.MA.run(close, window=8, ewm=True).ma
    ema_slow = vbt.MA.run(close, window=21, ewm=True).ma

    # Volatility indicator
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close

    # Volume indicators
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma

    # Price momentum
    price_momentum = close.pct_change(5)

    # Calculate rolling volatility to determine asset-specific parameters
    daily_returns = close.pct_change()
    rolling_volatility = daily_returns.rolling(20).std()

    # Classify asset based on volatility characteristics
    btc_vol_threshold = 0.015
    sol_vol_threshold = 0.035

    is_btc = rolling_volatility < btc_vol_threshold
    is_sol = rolling_volatility > sol_vol_threshold

    # Asset-specific parameter adjustments
    hysteresis_multiplier = pd.Series(1.0, index=df.index)
    hysteresis_multiplier[is_btc] = 1.33
    hysteresis_multiplier[is_sol] = 0.83

    volume_confirmation_factor = pd.Series(1.5, index=df.index)
    volume_confirmation_factor[is_btc] = 1.7
    volume_confirmation_factor[is_sol] = 1.3

    # Volatility factor calculation
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    base_hysteresis = 0.003
    hysteresis_band = base_hysteresis * hysteresis_multiplier * vol_factor

    # Enhanced trend signals
    ema_diff = (ema_fast - ema_slow) / close
    very_bullish = ema_diff > 2 * hysteresis_band
    moderately_bullish = (ema_diff > hysteresis_band) & (ema_diff <= 2 * hysteresis_band)
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)
    moderately_bearish = (ema_diff < -hysteresis_band) & (ema_diff >= -2 * hysteresis_band)
    very_bearish = ema_diff < -2 * hysteresis_band

    # Multi-factor conditions
    rsi_bullish = rsi > 50
    rsi_bearish = rsi < 50
    macd_bullish = macd_hist > 0
    macd_bearish = macd_hist < 0

    # Volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * volume_confirmation_factor

    # Funding rate analysis for contrarian signals
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        funding_extreme_long = funding > (funding_ma + 2 * funding_std)
        funding_extreme_short = funding < (funding_ma - 2 * funding_std)
    else:
        funding_extreme_long = pd.Series(False, index=df.index)
        funding_extreme_short = pd.Series(False, index=df.index)

    # Initialize position
    position = pd.Series(0.0, index=df.index)

    # Very bullish signals with full confirmation
    very_bullish_signal = very_bullish & vol_surge & obv_rising & rsi_bullish & macd_bullish & (price_momentum > 0)
    position[very_bullish_signal] = MAX_LEVERAGE

    # Strong bullish signals
    moderately_bullish_signal = moderately_bullish & vol_surge & obv_rising & rsi_bullish & macd_bullish & (price_momentum > 0)
    position[moderately_bullish_signal] = MAX_LEVERAGE * 0.7

    # Very bearish signals with full confirmation
    very_bearish_signal = very_bearish & vol_surge & obv_falling & rsi_bearish & macd_bearish & (price_momentum < 0)
    position[very_bearish_signal] = -MAX_LEVERAGE

    # Strong bearish signals
    moderately_bearish_signal = moderately_bearish & vol_surge & obv_falling & rsi_bearish & macd_bearish & (price_momentum < 0)
    position[moderately_bearish_signal] = -MAX_LEVERAGE * 0.7

    # In neutral zone: hold previous position
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # Contrarian signals from funding rates
    position[funding_extreme_long & (position > 0)] *= 0.5
    position[funding_extreme_long & (position <= 0)] = -MAX_LEVERAGE * 0.7
    
    position[funding_extreme_short & (position < 0)] *= 0.5
    position[funding_extreme_short & (position >= 0)] = MAX_LEVERAGE * 0.7

    # Dynamic leverage adjustment based on volatility
    high_vol = vol_factor > vol_factor.quantile(0.90)
    position[high_vol] = position[high_vol] * 0.7

    # Asset-specific risk management
    distance_from_ema = (close - ema_slow) / ema_slow
    
    overbought_threshold = pd.Series(0.1, index=df.index)
    overbought_threshold[is_btc] = 0.08
    overbought_threshold[is_sol] = 0.15
    
    oversold_threshold = pd.Series(-0.1, index=df.index)
    oversold_threshold[is_btc] = -0.08
    oversold_threshold[is_sol] = -0.15

    overbought = distance_from_ema > overbought_threshold
    oversold = distance_from_ema < oversold_threshold

    position[overbought & (position > 0)] *= 0.7
    position[oversold & (position < 0)] *= 0.7

    # Avoid excessive neutral positions
    zero_positions = (position == 0)
    position[zero_positions & (ema_fast > ema_slow)] = 1.0
    position[zero_positions & (ema_fast < ema_slow)] = -1.0

    # Clip to range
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