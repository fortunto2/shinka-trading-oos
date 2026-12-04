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
    Calculates position signal [-3.0, 3.0] with deep momentum reversion system:
    1. VWAP Spark: Daily VWAP vs 3-day VWAP indicates core market bias
    2. Momentum Cascade: MACD-RSI synchronicity detects acceleration
    3. Adaptive Traps: OBV divergence flags exhaustion during strong trends
    4. Volatility Grading: Tailors parameters to asset volatility profile
    5. Position Sculpting: Tiered leverage based on multi-layer confirmation
    """

    # IMPORT VBT FOR SPEED
    import vectorbt as vbt
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # --- VOLATILITY CLASSIFICATION (Key innovation: Asset-specific tuning) ---
    daily_vol = close.pct_change().rolling(24).std()
    vol_profile = daily_vol.rolling(72).mean().fillna(1.0)
    vol_factor = daily_vol / vol_profile
    
    # Asset-type quantization (BTC=stable, SOL=volatile)
    volatility_class = pd.qcut(vol_factor, 5, labels=False)
    btc_like = volatility_class < 1
    sol_like = volatility_class > 3

    # --- CORE TREND SYSTEM ---
    # Multi-timeframe VWAP (Critical power indicator)
    vwap_hourly = vbt.VWAP.run(close, volume, period=8).vwap  # Short-term
    vwap_daily = vbt.VWAP.run(close, volume, period=24).vwap  # Medium-term
    vwap_3day = vbt.VWAP.run(close, volume, period=72).vwap   # Long-term
    
    # Primary Bias: Hourly vs 3-day VWAP crossover
    bias_bullish = vwap_hourly > vwap_3day
    bias_bearish = vwap_hourly < vwap_3day
    
    # --- MOMENTUM ACCELERATION SYSTEM ---
    # MACD + RSI hybrid momentum (Reduces false signals)
    macd = vbt.MACD.run(close, 12, 26, 9)
    rsi = vbt.RSI.run(close, window=14).rsi
    
    # Momentum synchronicity filter 
    momentum_bullish = (macd.macd > macd.signal) & (rsi > 55)
    momentum_bearish = (macd.macd < macd.signal) & (rsi < 45)
    
    # ADX strength classifier
    adx = vbt.ADX.run(high, low, close, window=14).adx
    strong_trend = adx > 25
    weak_trend = adx < 20
    
    # --- VOLUME DIVERGENCE TRAPS (Key reversal signals) ---
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(24).mean()
    
    # Bullish accumulation: Price down, volume up
    bullish_divergence = (close < close.rolling(24).mean()) & (obv > obv_ma)
    
    # Bearish distribution: Price up, volume down
    bearish_divergence = (close > close.rolling(24).mean()) & (obv < obv_ma)
    
    # --- FUNDING RATE STRESS GAUGE ---
    funding_extreme_long = False
    funding_extreme_short = False
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_extreme_long = funding > 0.00015  # Overleveraged longs
        funding_extreme_short = funding < -0.00015  # Overleveraged shorts

    # --- DYNAMIC HYSTERESIS BANDS (Trade reduction innovation) ---     
    base_hysteresis = 0.004  # 0.4% base threshold
    hysteresis_band = base_hysteresis * vol_factor  # Volatility-adjusted

    # Apply asset-type calibration
    hysteresis_band = np.select(
        [btc_like, sol_like],
        [hysteresis_band * 1.3, hysteresis_band * 0.7],  # BTC wider, SOL tighter
        default=hysteresis_band
    )
    
    # Calculate VWAP triplet distance
    vwap_diff = (vwap_hourly - vwap_3day) / close
    strong_bull = vwap_diff > hysteresis_band
    strong_bear = vwap_diff < -hysteresis_band
    neutral_zone = (vwap_diff >= -hysteresis_band) & (vwap_diff <= hysteresis_band)
    
    # === POSITION SCULPTING ENGINE ===
    position = pd.Series(0.0, index=close.index)
    
    # TIER 1: AGGRESSIVE SIGNALS (3X)
    tier1_bull = (
        strong_bull & 
        momentum_bullish & 
        strong_trend &
        (vwap_hourly > vwap_daily)
    )
    position[tier1_bull] = MAX_LEVERAGE
    
    tier1_bear = (
        strong_bear & 
        momentum_bearish & 
        strong_trend &
        (vwap_hourly < vwap_daily)
    )
    position[tier1_bear] = -MAX_LEVERAGE
    
    # TIER 2: MODERATE SIGNALS (2.1X)
    tier2_bull = (
        strong_bull & 
        momentum_bullish & 
        weak_trend
    )
    position[tier2_bull] = MAX_LEVERAGE * 0.7
    
    tier2_bear = (
        strong_bear & 
        momentum_bearish & 
        weak_trend
    )
    position[tier2_bear] = -MAX_LEVERAGE * 0.7
    
    # TIER 3: REVERSION SIGNALS (1.5X) 
    position[bullish_divergence & ~bearish_divergence] = 1.5
    position[bearish_divergence & ~bullish_divergence] = -1.5
    
    # === ADVANCED RISK CONTROLS ===
    # Volatility cap (crucial for SOL-like assets)
    high_vol_scaling = pd.Series(1.0, index=close.index)
    high_vol_scaling[vol_factor > 1.8] = 0.6  # Slim positions in volatility storms
    position = position * high_vol_scaling
    
    # Trend exhaustion defenses
    overbought = (rsi > 70) & (close > vwap_3day * 1.08)
    oversold = (rsi < 30) & (close < vwap_3day * 0.92)
    position[overbought & (position > 0)] *= 0.4
    position[oversold & (position < 0)] *= 0.4
    
    # Funding rate countermeasures 
    position[funding_extreme_long & (position > 0)] *= 0.5  # Reduce longs
    position[funding_extreme_short & (position < 0)] *= 0.5  # Reduce shorts
    
    # Neutral zone: Preserve capital (maintain prior position) 
    position[neutral_zone] = pd.NA
    position = position.ffill().fillna(0)
    
    # Bias fallback: Default directional lean without confirmations 
    no_position_mask = (position.abs() < 0.1)
    position[no_position_mask & bias_bullish] = 0.8  # Mild bullish bias
    position[no_position_mask & bias_bearish] = -0.8 # Mild bearish bias
    
    # Leash check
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