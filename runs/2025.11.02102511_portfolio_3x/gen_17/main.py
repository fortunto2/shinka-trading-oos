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
    Adaptive Multi-Signal Portfolio Strategy.
    
    This strategy uses a modular approach combining multiple signals with
    adaptive parameters based on asset characteristics and market conditions.
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # Import VectorBT for indicators
    import vectorbt as vbt

    # Asset characterization for adaptive parameters
    avg_price = close.mean()
    price_volatility = close.pct_change().rolling(30).std().mean()
    
    # Adaptive parameters based on asset characteristics
    if avg_price > 10000:  # BTC
        # Higher price assets: more sensitive but less frequent trading
        base_hysteresis = 0.0025
        vol_sensitivity = 1.0
        trend_period_fast = 8
        trend_period_slow = 21
        momentum_period = 5
    elif avg_price > 1000:  # ETH
        # Mid-price assets: balanced approach
        base_hysteresis = 0.0035
        vol_sensitivity = 1.2
        trend_period_fast = 7
        trend_period_slow = 20
        momentum_period = 4
    else:  # SOL and others
        # Lower price assets: less sensitive but more responsive
        base_hysteresis = 0.0045
        vol_sensitivity = 1.5
        trend_period_fast = 6
        trend_period_slow = 18
        momentum_period = 3

    # 1. Trend Signal Component
    ema_fast = close.ewm(span=trend_period_fast).mean()
    ema_slow = close.ewm(span=trend_period_slow).mean()
    ema_diff = (ema_fast - ema_slow) / close
    
    # Adaptive hysteresis based on volatility
    volatility_adjustment = 1 + (price_volatility * 10)  # Higher vol = wider bands
    hysteresis_band = base_hysteresis * volatility_adjustment
    
    # State-based hysteresis to prevent whipsaws
    trend_state = pd.Series(0, index=close.index)
    for i in range(1, len(trend_state)):
        prev_state = trend_state.iloc[i-1]
        diff = ema_diff.iloc[i]
        
        if prev_state >= 0 and diff < -hysteresis_band:  # Switch to bearish
            trend_state.iloc[i] = -1
        elif prev_state <= 0 and diff > hysteresis_band:  # Switch to bullish
            trend_state.iloc[i] = 1
        else:
            trend_state.iloc[i] = prev_state  # Maintain previous state
    
    trend_signal = trend_state * 0.7  # 70% weight for trend

    # 2. Momentum Signal Component
    price_momentum = close.pct_change(momentum_period)
    ma_momentum = ema_fast.pct_change(momentum_period)
    
    # RSI for overbought/oversold
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_signal = (rsi - 50) / 50  # Normalize to -1 to 1
    
    # MACD histogram
    macd = vbt.MACD.run(close, 12, 26, 9)
    macd_norm = macd.hist / macd.hist.rolling(50).std()  # Normalize
    macd_signal = macd_norm.clip(-2, 2) / 2  # Limit to -1 to 1
    
    # Combined momentum signal
    momentum_combined = (price_momentum + ma_momentum + rsi_signal * 0.3 + macd_signal * 0.2) / 2
    momentum_signal = momentum_combined.clip(-1, 1) * 0.5  # 50% weight for momentum

    # 3. Volume Signal Component
    obv = vbt.OBV.run(close, volume).obv
    obv_ma = obv.rolling(20).mean()
    obv_diff = (obv - obv_ma) / obv_ma.abs()
    
    # Volume surge detection
    vol_ma = volume.rolling(20).mean()
    vol_ratio = volume / vol_ma
    vol_surge = (vol_ratio > 1.5).astype(float)
    
    # OBV confirmation
    obv_confirmation = np.sign(obv_diff)
    
    # Combined volume signal
    volume_signal = (vol_surge * obv_confirmation).clip(-1, 1) * 0.3  # 30% weight for volume

    # 4. Volatility Regime Component
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_regime = atr_pct / atr_pct.rolling(50).mean()
    
    # Volatility scaling factor (higher vol = lower leverage)
    vol_scaling = 1 / np.sqrt(np.maximum(vol_regime, 0.5)) * vol_sensitivity
    volatility_signal = vol_scaling.clip(0.5, 2.0)  # 0.5x to 2x scaling

    # 5. Funding Rate Component (if available)
    funding_signal = pd.Series(1.0, index=close.index)
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        funding_ma = funding.rolling(24).mean()
        funding_std = funding.rolling(168).std()  # Weekly std
        
        # Z-score normalization
        funding_z = (funding - funding_ma) / funding_std
        
        # Contrarian adjustment
        funding_adj = -funding_z * 0.1  # Up to 10% position adjustment
        funding_signal = (1 + funding_adj).clip(0.8, 1.2)

    # 6. Trend Exhaustion Component
    distance_from_ema = (close - ema_slow) / ema_slow
    exhaustion_threshold = 0.1 + (price_volatility * 2)  # Adaptive threshold
    
    # Exhaustion signal (reduces position when overextended)
    overbought = distance_from_ema > exhaustion_threshold
    oversold = distance_from_ema < -exhaustion_threshold
    
    exhaustion_factor = pd.Series(1.0, index=close.index)
    exhaustion_factor[overbought] = 0.7
    exhaustion_factor[oversold] = 0.7

    # 7. Combine All Signals
    # Weighted combination of directional signals
    directional_signal = (trend_signal + momentum_signal + volume_signal).clip(-1, 1)
    
    # Apply leverage scaling factors
    position = directional_signal * MAX_LEVERAGE
    position = position * volatility_signal  # Volatility adjustment
    position = position * funding_signal     # Funding adjustment
    position = position * exhaustion_factor  # Exhaustion adjustment

    # 8. State Preservation and Smoothing
    # Forward fill to maintain positions during neutral periods
    position_ff = position.fillna(method='ffill').fillna(0)
    
    # Apply final clipping
    final_position = position_ff.clip(-MAX_LEVERAGE, MAX_LEVERAGE)
    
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