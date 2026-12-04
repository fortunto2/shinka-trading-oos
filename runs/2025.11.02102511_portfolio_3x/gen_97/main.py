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

    # Asset-specific parameter tuning
    avg_price = close.mean()
    if avg_price > 10000:  # BTC
        rsi_window = 14
        macd_fast = 12
        macd_slow = 26
        macd_signal = 9
        divergence_window = 30
        volatility_window = 14
        volume_window = 20
        min_hold_periods = 12
        volatility_multiplier = 0.85
    elif avg_price > 1000:  # ETH
        rsi_window = 10
        macd_fast = 9
        macd_slow = 21
        macd_signal = 7
        divergence_window = 25
        volatility_window = 12
        volume_window = 15
        min_hold_periods = 10
        volatility_multiplier = 0.8
    else:  # SOL
        rsi_window = 8
        macd_fast = 7
        macd_slow = 19
        macd_signal = 6
        divergence_window = 20
        volatility_window = 10
        volume_window = 12
        min_hold_periods = 8
        volatility_multiplier = 0.75

    # Calculate core indicators
    rsi = vbt.RSI.run(close, window=rsi_window).rsi
    macd = vbt.MACD.run(close, macd_fast, macd_slow, macd_signal)
    macd_hist = macd.hist
    
    # Volume indicators
    vol_ma = volume.rolling(volume_window).mean()
    vol_ratio = volume / vol_ma
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(5) / 5
    
    # Volatility indicators
    atr = vbt.ATR.run(high, low, close, window=volatility_window).atr
    atr_pct = atr / close
    volatility_regime = atr_pct / atr_pct.rolling(50).mean()
    
    # Price momentum
    price_momentum = close.pct_change(5)
    
    # Divergence detection
    # Calculate local highs/lows for price and RSI
    price_highs = (close == close.rolling(divergence_window, center=True).max())
    price_lows = (close == close.rolling(divergence_window, center=True).min())
    rsi_highs = (rsi == rsi.rolling(divergence_window, center=True).max())
    rsi_lows = (rsi == rsi.rolling(divergence_window, center=True).min())
    
    # Regular bearish divergence: price makes higher high, RSI makes lower high
    bearish_divergence = (price_highs.shift(divergence_window//2) & 
                         rsi_highs & 
                         (close > close.shift(divergence_window)) & 
                         (rsi < rsi.shift(divergence_window)))
    
    # Regular bullish divergence: price makes lower low, RSI makes higher low
    bullish_divergence = (price_lows.shift(divergence_window//2) & 
                         rsi_lows & 
                         (close < close.shift(divergence_window)) & 
                         (rsi > rsi.shift(divergence_window)))
    
    # Hidden bearish divergence: price makes lower high, RSI makes higher high
    hidden_bearish_divergence = (price_highs.shift(divergence_window//2) & 
                                rsi_highs & 
                                (close < close.shift(divergence_window)) & 
                                (rsi > rsi.shift(divergence_window)))
    
    # Hidden bullish divergence: price makes higher low, RSI makes lower low
    hidden_bullish_divergence = (price_lows.shift(divergence_window//2) & 
                                rsi_lows & 
                                (close > close.shift(divergence_window)) & 
                                (rsi < rsi.shift(divergence_window)))
    
    # Momentum confirmation signals
    strong_bullish_momentum = (macd_hist > 0) & (macd_hist > macd_hist.shift(1)) & (price_momentum > 0)
    strong_bearish_momentum = (macd_hist < 0) & (macd_hist < macd_hist.shift(1)) & (price_momentum < 0)
    
    # Volume confirmation
    volume_confirmation = vol_ratio > 1.5
    obv_confirmation = obv_slope > 0
    
    # Create composite signals with weights
    # Bullish signals (0-3 scale)
    bullish_strength = pd.Series(0.0, index=df.index)
    bullish_strength[bullish_divergence] += 1.0
    bullish_strength[hidden_bullish_divergence] += 0.5
    bullish_strength[strong_bullish_momentum] += 1.0
    bullish_strength[volume_confirmation & obv_confirmation] += 0.5
    
    # Bearish signals (0-3 scale)
    bearish_strength = pd.Series(0.0, index=df.index)
    bearish_strength[bearish_divergence] += 1.0
    bearish_strength[hidden_bearish_divergence] += 0.5
    bearish_strength[strong_bearish_momentum] += 1.0
    bearish_strength[volume_confirmation & ~obv_confirmation] += 0.5
    
    # Determine primary trend
    ema_trend = close.ewm(span=50).mean()
    primary_uptrend = close > ema_trend
    primary_downtrend = close < ema_trend
    
    # Position calculation
    position = pd.Series(0.0, index=df.index)
    
    # Strong bullish setup
    strong_bull = (bullish_strength >= 2.0) & (bearish_strength < 1.0)
    position[strong_bull & primary_uptrend] = MAX_LEVERAGE
    position[strong_bull & primary_downtrend] = MAX_LEVERAGE * 0.7  # Counter-trend but strong signal
    
    # Moderate bullish setup
    moderate_bull = (bullish_strength >= 1.0) & (bullish_strength < 2.0) & (bearish_strength < 1.5)
    position[moderate_bull] = MAX_LEVERAGE * 0.6
    
    # Strong bearish setup
    strong_bear = (bearish_strength >= 2.0) & (bullish_strength < 1.0)
    position[strong_bear & primary_downtrend] = -MAX_LEVERAGE
    position[strong_bear & primary_uptrend] = -MAX_LEVERAGE * 0.7  # Counter-trend but strong signal
    
    # Moderate bearish setup
    moderate_bear = (bearish_strength >= 1.0) & (bearish_strength < 2.0) & (bullish_strength < 1.5)
    position[moderate_bear] = -MAX_LEVERAGE * 0.6
    
    # Weak signals - follow primary trend
    weak_condition = (bullish_strength < 1.0) & (bearish_strength < 1.0)
    position[weak_condition & primary_uptrend] = MAX_LEVERAGE * 0.3
    position[weak_condition & primary_downtrend] = -MAX_LEVERAGE * 0.3
    
    # Apply hysteresis to prevent whipsaws
    # Only change position if signal strength changes significantly
    position_change = position.diff().abs()
    significant_change = position_change > (MAX_LEVERAGE * 0.5)
    
    # Forward fill positions unless there's a significant change
    filled_position = pd.Series(0.0, index=df.index)
    current_pos = 0.0
    
    for i in range(len(position)):
        if i == 0:
            filled_position.iloc[i] = position.iloc[i]
            current_pos = position.iloc[i]
        else:
            if significant_change.iloc[i] or abs(position.iloc[i]) > abs(current_pos):
                filled_position.iloc[i] = position.iloc[i]
                current_pos = position.iloc[i]
            else:
                filled_position.iloc[i] = current_pos
    
    # Apply minimum hold period
    final_position = pd.Series(0.0, index=df.index)
    current_position = 0.0
    hold_counter = 0
    
    for i in range(len(filled_position)):
        if hold_counter > 0:
            final_position.iloc[i] = current_position
            hold_counter -= 1
        else:
            target_pos = filled_position.iloc[i]
            # Only change position if it's a significant change
            if abs(target_pos - current_position) > (MAX_LEVERAGE * 0.4):
                current_position = target_pos
                hold_counter = min_hold_periods - 1
                final_position.iloc[i] = current_position
            else:
                final_position.iloc[i] = current_position
    
    # Volatility adjustment
    vol_scale = np.where(volatility_regime > 2.0, 0.5,
                        np.where(volatility_regime > 1.5, 0.7,
                                np.where(volatility_regime < 0.5, 1.2, 1.0)))
    final_position = final_position * vol_scale * volatility_multiplier
    
    # Funding rate adjustment
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Asset-specific funding thresholds
        if avg_price > 10000:  # BTC
            extreme_long = funding > 0.0002
            extreme_short = funding < -0.0002
        else:
            extreme_long = funding > 0.0001
            extreme_short = funding < -0.0001
            
        # Reduce long positions when funding is extremely positive
        final_position[extreme_long & (final_position > 0)] *= 0.7
        final_position[extreme_long & (final_position <= 0)] = -MAX_LEVERAGE * 0.5
        
        # Reduce short positions when funding is extremely negative
        final_position[extreme_short & (final_position < 0)] *= 0.7
        final_position[extreme_short & (final_position >= 0)] = MAX_LEVERAGE * 0.5
    
    # Ensure position stays within bounds
    final_position = final_position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)
    
    return final_position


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