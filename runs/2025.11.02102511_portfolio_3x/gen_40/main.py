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
    Enhanced Adaptive Confidence Strategy V2
    Key improvements:
    1. Added MACD histogram momentum confirmation
    2. Bollinger Band squeeze detection for breakouts
    3. Dynamic position scaling based on trend strength
    4. Volatility-regime specific parameters
    5. Enhanced BTC-specific momentum filters
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # ========================================================================
    # VOLATILITY REGIME DETECTION (for parameter adaptation)
    # ========================================================================
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct / atr_pct.rolling(50).mean()
    
    # Classify volatility regime
    high_vol = vol_factor > 1.4
    low_vol = vol_factor < 0.8
    normal_vol = ~high_vol & ~low_vol

    # ========================================================================
    # CORE TREND DETECTION WITH ADAPTIVE HYSTERESIS
    # ========================================================================
    # Use faster EMAs in low volatility, slower in high volatility
    ema_fast_window = 8
    ema_slow_window = 21
    
    # Adjust windows based on volatility
    ema_fast_window = np.where(low_vol, 6, ema_fast_window)
    ema_fast_window = np.where(high_vol, 10, ema_fast_window)
    ema_slow_window = np.where(low_vol, 18, ema_slow_window)
    ema_slow_window = np.where(high_vol, 30, ema_slow_window)
    
    ema_fast = close.ewm(span=ema_fast_window, adjust=False).mean()
    ema_slow = close.ewm(span=ema_slow_window, adjust=False).mean()

    # Dynamic hysteresis band (wider in high volatility)
    ema_diff = (ema_fast - ema_slow) / close
    base_band = 0.0025
    hysteresis_band = base_band * np.where(high_vol, 1.6, 1.0)
    
    strong_bull = ema_diff > hysteresis_band
    strong_bear = ema_diff < -hysteresis_band
    neutral_zone = (ema_diff >= -hysteresis_band) & (ema_diff <= hysteresis_band)

    # Base position from EMA trend
    base_position = pd.Series(0.0, index=df.index)
    base_position[strong_bull] = MAX_LEVERAGE
    base_position[strong_bear] = -MAX_LEVERAGE
    base_position[neutral_zone] = np.nan
    base_position = base_position.fillna(method='ffill').fillna(0)

    # ========================================================================
    # CONFIRMATION INDICATORS (with BTC-specific enhancements)
    # ========================================================================
    # 1. VOLUME ANALYSIS - Surge detection
    vol_ma = volume.rolling(20).mean()
    vol_surge = volume > vol_ma * 1.5

    # 2. OBV MOMENTUM - Stronger weight for BTC
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_slope = obv.diff(3)
    obv_rising = (obv > obv_ma) & (obv_slope > 0)
    obv_falling = (obv < obv_ma) & (obv_slope < 0)
    
    # 3. RSI MOMENTUM - Stricter for BTC
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_bull = rsi > 50
    rsi_bear = rsi < 50
    
    # BTC-specific stricter thresholds
    if 'BTC' in df.columns:
        rsi_bull = rsi > 55
        rsi_bear = rsi < 45

    # 4. MACD MOMENTUM - New confirmation
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_hist = macd.hist
    macd_bull = macd_hist > 0
    macd_bear = macd_hist < 0

    # 5. BOLLINGER BAND SQUEEZE - Breakout detection
    bb = vbt.BBANDS.run(close, window=20, alpha=2)
    bb_width = (bb.upper - bb.lower) / bb.middle
    squeeze_threshold = bb_width.rolling(50).quantile(0.2)
    squeeze = bb_width < squeeze_threshold
    
    # 6. FUNDING RATE - Contrarian signals
    funding_ok = pd.Series(True, index=df.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ok = funding.abs() < 0.0001

    # ========================================================================
    # DYNAMIC POSITION SCALING
    # ========================================================================
    # Confidence scoring (0-5 points)
    confirm_bull = vol_surge & obv_rising & rsi_bull & macd_bull & funding_ok
    confirm_bear = vol_surge & obv_falling & rsi_bear & macd_bear & funding_ok
    
    # Breakout multiplier for squeeze conditions
    squeeze_bull = squeeze & (close > bb.upper)
    squeeze_bear = squeeze & (close < bb.lower)
    
    # Position calculation
    position = base_position.copy()
    
    # Strong signals (full leverage)
    position[confirm_bull & (base_position > 0)] = MAX_LEVERAGE
    position[confirm_bear & (base_position < 0)] = -MAX_LEVERAGE
    
    # Breakout signals (full leverage regardless of base trend)
    position[squeeze_bull] = MAX_LEVERAGE
    position[squeeze_bear] = -MAX_LEVERAGE
    
    # Moderate signals (reduced leverage)
    moderate_bull = (obv_rising & rsi_bull & funding_ok) & ~confirm_bull
    moderate_bear = (obv_falling & rsi_bear & funding_ok) & ~confirm_bear
    position[moderate_bull & (position >= 0)] = MAX_LEVERAGE * 0.7
    position[moderate_bear & (position <= 0)] = -MAX_LEVERAGE * 0.7

    # ========================================================================
    # RISK MANAGEMENT
    # ========================================================================
    # Volatility scaling (more aggressive reduction)
    vol_reduction = np.clip(vol_factor - 1.0, 0, 1.0)
    position = position * (1 - vol_reduction * 0.5)
    
    # Trend exhaustion
    distance = (close - ema_slow) / ema_slow
    overextended = distance.abs() > 0.1
    position[overextended] = position[overextended] * 0.7

    # Final processing
    position = position.ffill().clip(-MAX_LEVERAGE, MAX_LEVERAGE)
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