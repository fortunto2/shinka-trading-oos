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
    Calculate hybrid adaptive position signal combining divergence, funding rate, and momentum.

    This strategy features:
    1. Multi-dimensional divergence analysis (OBV, RSI, MACD) with asset-specific parameters
    2. Enhanced funding rate analysis with wider bands for BTC
    3. Multi-EMA trend confirmation with MACD histogram
    4. Volatility-adaptive position sizing
    5. Momentum-based leverage scaling
    6. Asset-specific risk management

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Calculate volatility profile to determine asset type
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()
    
    # Classify asset type based on volatility profile
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03
    
    # Set asset-specific parameters
    if is_btc:
        # BTC parameters
        obv_slope_period = 40
        min_price_move = 0.025
        hysteresis_base = 0.5
        min_hold_period = 24
        momentum_scale = 0.7
        funding_band_multiplier = 2.7
    elif is_eth:
        # ETH parameters
        obv_slope_period = 35
        min_price_move = 0.02
        hysteresis_base = 0.4
        min_hold_period = 18
        momentum_scale = 1.0
        funding_band_multiplier = 2.5
    else:  # SOL
        # SOL parameters
        obv_slope_period = 25
        min_price_move = 0.015
        hysteresis_base = 0.3
        min_hold_period = 12
        momentum_scale = 1.3
        funding_band_multiplier = 2.3

    # 2. Multi-dimensional divergence analysis
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = (obv - obv.shift(obv_slope_period)) / obv_slope_period
    obv_slope_smooth = obv_slope.ewm(span=12).mean()
    
    price_slope = (close - close.shift(obv_slope_period)) / obv_slope_period
    price_slope_smooth = price_slope.ewm(span=12).mean()
    
    price_range = (close.rolling(obv_slope_period).max() - close.rolling(obv_slope_period).min()) / close
    
    # OBV divergence with minimum price move
    bullish_obv_div = (
        (obv_slope_smooth > 0) &
        (price_slope_smooth < 0) &
        (price_range > min_price_move)
    )
    bearish_obv_div = (
        (obv_slope_smooth < 0) &
        (price_slope_smooth > 0) &
        (price_range > min_price_move)
    )
    
    # RSI divergence
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_slope = (rsi - rsi.shift(14)) / 14
    rsi_price_slope = (close - close.shift(14)) / 14
    bullish_rsi_div = (rsi_slope > 0) & (rsi < 30) & (rsi_price_slope < 0) & (price_range > min_price_move * 0.8)
    bearish_rsi_div = (rsi_slope < 0) & (rsi > 70) & (rsi_price_slope > 0) & (price_range > min_price_move * 0.8)
    
    # MACD divergence and confirmation
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist
    macd_slope = (macd_hist - macd_hist.shift(9)) / 9
    bullish_macd_div = (macd_slope > 0) & (macd_hist < 0)
    bearish_macd_div = (macd_slope < 0) & (macd_hist > 0)
    macd_confirmed_bull = macd_hist > 0
    macd_confirmed_bear = macd_hist < 0

    # 3. Enhanced Funding Rate Analysis
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    funding_extreme_long = funding_rate > (funding_ma + funding_band_multiplier * funding_std)
    funding_extreme_short = funding_rate < (funding_ma - funding_band_multiplier * funding_std)
    
    funding_trend = (funding_rate - funding_rate.shift(24)) / 24
    funding_reversal_bull = (funding_trend > 0) & (funding_rate < funding_ma) & (close < close.ewm(span=20).mean())
    funding_reversal_bear = (funding_trend < 0) & (funding_rate > funding_ma) & (close > close.ewm(span=20).mean())

    # 4. Multi-Timeframe Trend and Momentum
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    ema_50 = close.ewm(span=50).mean() if not is_sol else close.ewm(span=40).mean()
    
    ema_8_slope = ema_8.diff(5)
    ema_21_slope = ema_21.diff(5)
    ema_50_slope = ema_50.diff(5)
    
    # Trend confirmation with MACD
    price_trend_bull = (
        (ema_8 > ema_21) &
        (ema_21 > ema_50) &
        (ema_8_slope > 0) &
        macd_confirmed_bull
    )
    price_trend_bear = (
        (ema_8 < ema_21) &
        (ema_21 < ema_50) &
        (ema_8_slope < 0) &
        macd_confirmed_bear
    )
    
    # Momentum strength
    momentum_ratio = ema_8 / ema_50
    momentum_strength = (momentum_ratio - 1).abs()

    # 5. Volatility-based Adaptive Hysteresis
    vol_window = 60 if is_btc else (50 if is_eth else 40)
    vol_median = atr_pct.rolling(vol_window).median()
    vol_factor = atr_pct / vol_median.replace(0, np.nan).fillna(method='bfill')
    adaptive_threshold = hysteresis_base * vol_factor.clip(0.6, 1.5)

    # 6. Composite Signal Generation
    div_signal = pd.Series(0.0, index=df.index)
    div_signal[bullish_obv_div] += 0.8
    div_signal[bearish_obv_div] -= 0.8
    div_signal[bullish_rsi_div] += 0.7
    div_signal[bearish_rsi_div] -= 0.7
    div_signal[bullish_macd_div] += 0.6
    div_signal[bearish_macd_div] -= 0.6
    
    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[funding_extreme_long] = -1.0
    funding_signal[funding_extreme_short] = 1.0
    funding_signal[funding_reversal_bull] = 0.4
    funding_signal[funding_reversal_bear] = -0.4
    
    price_signal = pd.Series(0.0, index=df.index)
    price_signal[price_trend_bull] = 0.7
    price_signal[price_trend_bear] = -0.7
    
    raw_signal = div_signal + funding_signal + price_signal

    # 7. Volume Confirmation
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > (vol_ma * 1.8)
    vol_weak = volume < (vol_ma * 0.6)
    vol_multiplier = pd.Series(1.0, index=df.index)
    vol_multiplier[vol_surge] = 1.4
    vol_multiplier[vol_weak] = 0.6

    # 8. Position Determination
    position = pd.Series(0.0, index=df.index)
    strong_signal_multiplier = 1.3 * (0.9 if is_btc else (1.0 if is_eth else 1.2))
    
    strong_buy = raw_signal > strong_signal_multiplier
    strong_sell = raw_signal < -strong_signal_multiplier
    mod_buy = (raw_signal > adaptive_threshold) & (raw_signal <= strong_signal_multiplier)
    mod_sell = (raw_signal < -adaptive_threshold) & (raw_signal >= -strong_signal_multiplier)
    
    position[strong_buy] = 3.0
    position[strong_sell] = -3.0
    position[mod_buy] = 1.8
    position[mod_sell] = -1.8
    
    # Hold previous position in neutral zone
    neutral = (raw_signal >= -adaptive_threshold) & (raw_signal <= adaptive_threshold)
    position[neutral] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)
    
    # Apply volume multiplier
    position = position * vol_multiplier

    # 9. Risk Management
    # Volatility-based position sizing
    vol_reduction = 1 - (atr_pct / atr_pct.rolling(50).quantile(0.9)).clip(0, 0.5)
    position = position * vol_reduction
    
    # Momentum-based leverage scaling
    momentum_factor = 1 + (momentum_strength * momentum_scale).clip(0, 1.2)
    position = position * momentum_factor
    
    # BTC-specific protection
    if is_btc:
        price_drop = (close / close.rolling(24).max() - 1) < -0.025
        price_rise = (close / close.rolling(24).min() - 1) > 0.025
        position[(position > 0) & price_drop] *= 0.5
        position[(position < 0) & price_rise] *= 0.5
    
    # SOL-specific rules
    if is_sol:
        extreme_vol = atr_pct > atr_pct.rolling(50).quantile(0.9)
        position[extreme_vol] *= 0.7
        
        # Follow strong trends
        strong_trend_up = (ema_8 > ema_21) & (ema_21 > ema_50) & (ema_8_slope > ema_8_slope.rolling(10).mean() * 1.5)
        strong_trend_down = (ema_8 < ema_21) & (ema_21 < ema_50) & (ema_8_slope < ema_8_slope.rolling(10).mean() * 1.5)
        position[strong_trend_up & (position < 0)] = 1.5
        position[strong_trend_down & (position > 0)] = -1.5

    # 10. Trading Frequency Reduction
    position_changed = position.diff().abs() > 0.1
    hold_mask = position_changed.rolling(min_hold_period).sum() > 0
    position = position.where(hold_mask, position.shift(1))
    
    # Final smoothing and clipping
    position = position.ewm(span=3).mean()
    position = position.clip(-3.0, 3.0)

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