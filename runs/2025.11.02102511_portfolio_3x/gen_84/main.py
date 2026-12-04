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

    # Asset-specific parameter tuning with balanced approach
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        base_hysteresis_band = 0.004
        min_hold_periods = 12
        vol_surge_threshold = 1.6
        exhaustion_threshold = 0.15
        volatility_adjustment = 0.85
        # Optimized RSI bounds for BTC based on successful programs
        rsi_bullish_lower = 30
        rsi_bullish_upper = 75
        rsi_bearish_lower = 25
        rsi_bearish_upper = 70
    elif avg_price > 1000:  # ETH
        base_hysteresis_band = 0.005
        min_hold_periods = 14
        vol_surge_threshold = 1.7
        exhaustion_threshold = 0.14
        volatility_adjustment = 0.8
        # Standard symmetric RSI bounds for ETH
        rsi_bullish_lower = 30
        rsi_bullish_upper = 70
        rsi_bearish_lower = 30
        rsi_bearish_upper = 70
    else:  # SOL
        base_hysteresis_band = 0.007
        min_hold_periods = 16
        vol_surge_threshold = 1.9
        exhaustion_threshold = 0.18
        volatility_adjustment = 0.75
        # Conservative RSI bounds for volatile SOL
        rsi_bullish_lower = 35
        rsi_bullish_upper = 65
        rsi_bearish_lower = 35
        rsi_bearish_upper = 65

    # Core trend indicators - EMA crossover (8/21)
    ema_fast = close.ewm(span=8).mean()
    ema_slow = close.ewm(span=21).mean()

    # Adaptive hysteresis bands based on volatility
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    volatility_condition = atr_pct / atr_pct.rolling(50).mean()

    # Dynamically adjust hysteresis bands based on volatility
    hysteresis_band = np.where(
        volatility_condition > 1.5,
        base_hysteresis_band * (1 + (volatility_condition - 1.5) * 0.5),  # Widen bands during high volatility
        base_hysteresis_band
    )

    # EMA difference with adaptive hysteresis bands
    ema_diff = (ema_fast - ema_slow) / close
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # Enhanced Volume Confirmation System =======================================
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * vol_surge_threshold

    # OBV momentum
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_rising = obv > obv_ma
    obv_falling = obv < obv_ma

    # Momentum confirmation with MACD ==========================================
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_bullish = macd.hist > 0
    macd_bearish = macd.hist < 0

    # RSI for overbought/oversold conditions ==================================
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bullish = (rsi > rsi_bullish_lower) & (rsi < rsi_bullish_upper)
    rsi_bearish = (rsi < rsi_bearish_upper) & (rsi > rsi_bearish_lower)

    # Position calculation with multi-signal confirmation ======================
    position = pd.Series(0.0, index=df.index)

    # STRONG SIGNALS (multiple confirmations) =================================
    strong_bullish_signal = strong_bull & vol_surge & obv_rising & macd_bullish & rsi_bullish
    strong_bearish_signal = strong_bear & vol_surge & obv_falling & macd_bearish & rsi_bearish

    position[strong_bullish_signal] = MAX_LEVERAGE
    position[strong_bearish_signal] = -MAX_LEVERAGE

    # MODERATE SIGNALS (majority confirmation) ================================
    moderate_bullish = strong_bull & ((vol_surge & obv_rising) | (macd_bullish & rsi_bullish))
    moderate_bearish = strong_bear & ((vol_surge & obv_falling) | (macd_bearish & rsi_bearish))

    position[moderate_bullish & (position == 0)] = MAX_LEVERAGE * 0.8
    position[moderate_bearish & (position == 0)] = -MAX_LEVERAGE * 0.8

    # WEAK SIGNALS (basic trend confirmation) =================================
    weak_bullish = strong_bull & (vol_surge | obv_rising | macd_bullish)
    weak_bearish = strong_bear & (vol_surge | obv_falling | macd_bearish)

    position[weak_bullish & (position == 0)] = MAX_LEVERAGE * 0.5
    position[weak_bearish & (position == 0)] = -MAX_LEVERAGE * 0.5

    # Hold positions through neutral zones
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0)

    # Enhanced Funding Rate Contrarian Signals =================================
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(24).std()

        # Dynamic thresholds
        extreme_long = funding > (funding_ma + 2 * funding_std)
        extreme_short = funding < (funding_ma - 2 * funding_std)

        # Only apply when trend is weak
        weak_trend = ema_diff.abs() < (hysteresis_band * 1.5)

        position[extreme_long & weak_trend & (position > 0)] *= 0.3
        position[extreme_long & weak_trend & (position <= 0)] = -MAX_LEVERAGE * 0.7

        position[extreme_short & weak_trend & (position < 0)] *= 0.3
        position[extreme_short & weak_trend & (position >= 0)] = MAX_LEVERAGE * 0.7

    # Precision Volatility Scaling ===========================================
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()

    # Three-tiered volatility adjustment
    vol_scale = np.where(vol_factor > 1.8, 0.6,
                        np.where(vol_factor > 1.4, 0.8, 1.0))
    position = position * vol_scale * volatility_adjustment

    # Trend Exhaustion Protection ============================================
    distance_from_ema = (close - ema_slow) / ema_slow
    overbought = distance_from_ema > exhaustion_threshold
    oversold = distance_from_ema < -exhaustion_threshold

    position[overbought & (position > 0)] *= 0.7
    position[oversold & (position < 0)] *= 0.7

    # Minimum hold period enforcement ========================================
    current_position = 0
    hold_counter = 0
    position_final = pd.Series(0.0, index=close.index)

    for i in range(len(position)):
        if hold_counter > 0:
            position_final.iloc[i] = current_position
            hold_counter -= 1
        else:
            if abs(position.iloc[i]) > 0.5:  # Only meaningful position changes
                current_position = position.iloc[i]
                hold_counter = min_hold_periods - 1
            position_final.iloc[i] = current_position

    # Default Trend Following ================================================
    no_position = (position_final == 0)
    position_final[no_position & (ema_diff > 0)] = MAX_LEVERAGE * 0.3
    position_final[no_position & (ema_diff <= 0)] = -MAX_LEVERAGE * 0.3

    return position_final.clip(-MAX_LEVERAGE, MAX_LEVERAGE)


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