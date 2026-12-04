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

    # Core momentum indicators
    rsi = vbt.RSI.run(close, window=14).rsi
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist

    # Trend indicators
    ema_fast = vbt.MA.run(close, window=8, ewm=True).ma
    ema_slow = vbt.MA.run(close, window=21, ewm=True).ma
    ema_50 = vbt.MA.run(close, window=50, ewm=True).ma  # Primary trend filter
    
    # Volatility indicator
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # Trend strength indicator
    adx = vbt.ADX.run(high, low, close, window=14).adx
    
    # Volume indicators
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma

    # Calculate rolling volatility for asset classification
    daily_returns = close.pct_change()
    rolling_volatility = daily_returns.rolling(20).std()
    
    # Asset classification thresholds
    btc_vol_threshold = 0.015
    sol_vol_threshold = 0.035
    is_btc = rolling_volatility < btc_vol_threshold
    is_sol = rolling_volatility > sol_vol_threshold
    is_eth = ~is_btc & ~is_sol

    # Asset-specific parameters
    vol_surge_factor = pd.Series(1.5, index=df.index)  # Default
    vol_surge_factor[is_btc] = 1.7  # BTC requires stronger volume confirmation
    vol_surge_factor[is_sol] = 1.3  # SOL accepts weaker volume confirmation
    
    adx_threshold = pd.Series(25, index=df.index)  # Default
    adx_threshold[is_btc] = 20   # BTC needs less trend strength
    adx_threshold[is_sol] = 30   # SOL needs stronger trend confirmation

    # Dynamic hysteresis scaling
    base_hysteresis = 0.003
    hysteresis_band = base_hysteresis * vol_factor
    hysteresis_band = hysteresis_band.clip(0.002, 0.01)  # Keep within reasonable bounds

    # Trend signals with adaptive hysteresis
    ema_diff = (ema_fast - ema_slow) / close
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # Volume confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_factor

    # Primary trend filter
    primary_bull = close > ema_50
    primary_bear = close < ema_50

    # Initialize position
    position = pd.Series(0.0, index=df.index)

    # Momentum strength calculation
    rsi_strength = (rsi - 50) / 50  # -1 to 1, 0=neutral
    macd_strength = macd_hist / close.rolling(20).std().replace(0, 0.001)
    momentum_factor = (rsi_strength * 0.6 + macd_strength * 0.4).clip(-1, 1)

    # Strong bullish signals
    bull_conditions = (
        strong_bull & 
        primary_bull &
        obv_rising &
        vol_surge &
        (adx > adx_threshold)
    )
    position[bull_conditions] = MAX_LEVERAGE * (0.7 + 0.3 * momentum_factor[bull_conditions].clip(0, 1))

    # Strong bearish signals
    bear_conditions = (
        strong_bear & 
        primary_bear &
        ~obv_rising &
        vol_surge &
        (adx > adx_threshold)
    )
    position[bear_conditions] = -MAX_LEVERAGE * (0.7 + 0.3 * (-momentum_factor[bear_conditions]).clip(0, 1))

    # Moderate signals (weaker confirmation)
    position[strong_bull & primary_bull & ~vol_surge] = MAX_LEVERAGE * 0.5
    position[strong_bear & primary_bear & ~vol_surge] = -MAX_LEVERAGE * 0.5

    # Contrarian funding signals (with momentum confirmation)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()
        
        # Extreme funding conditions
        extreme_long = funding > (funding_ma + 2 * funding_std)
        extreme_short = funding < (funding_ma - 2 * funding_std)
        
        # Contrarian long (short squeeze setup)
        contrarian_long = extreme_short & (momentum_factor > 0.3) & (rsi < 40)
        position[contrarian_long] = MAX_LEVERAGE * 0.8
        
        # Contrarian short (long squeeze setup)
        contrarian_short = extreme_long & (momentum_factor < -0.3) & (rsi > 60)
        position[contrarian_short] = -MAX_LEVERAGE * 0.8

    # In neutral zone: hold previous position
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # Volatility-based position scaling
    high_vol = vol_factor > 1.5
    position[high_vol] = position[high_vol] * 0.7

    # Default to primary trend when no position
    zero_position = (position == 0)
    position[zero_position & primary_bull] = MAX_LEVERAGE * 0.3
    position[zero_position & primary_bear] = -MAX_LEVERAGE * 0.3

    # Final clipping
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