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
    Calculate position signals using volatility-adaptive hysteresis with momentum scaling.

    This simplified yet powerful strategy focuses on:
    1. Volatility-adaptive hysteresis zones to prevent whipsaws
    2. Trend strength confirmation via ADX to filter weak signals
    3. Continuous momentum-based position scaling for optimal risk exposure
    4. Asset-specific minimum holding periods to reduce fee drag
    5. Adaptive leverage scaling based on signal confidence and volatility
    
    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Calculate asset volatility profile
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()
    
    # Determine asset type (for parameter selection)
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03

    # 2. Asset-specific parameter selection
    if is_btc:
        # BTC parameters (less volatile)
        period_fast = 10
        period_slow = 25
        min_hold_periods = 12  # 12-hour minimum hold
        funding_mult = 2.8
        volatility_factor = 0.7
        adx_threshold = 22
        trend_factor = 1.05
    elif is_eth:
        # ETH parameters (medium volatility)
        period_fast = 8
        period_slow = 21
        min_hold_periods = 8
        funding_mult = 2.5
        volatility_factor = 0.9
        adx_threshold = 20
        trend_factor = 1.0
    else:  # SOL
        # SOL parameters (more volatile)
        period_fast = 6
        period_slow = 18
        min_hold_periods = 6
        funding_mult = 2.2
        volatility_factor = 1.1
        adx_threshold = 18
        trend_factor = 0.95

    # 3. Core indicator calculations
    
    # Trend indicators
    ema_fast = close.ewm(span=period_fast, adjust=False).mean()
    ema_slow = close.ewm(span=period_slow, adjust=False).mean()
    ema_momentum = ema_fast - ema_slow
    
    # Trend strength (ADX)
    adx = vbt.ADX.run(high, low, close, window=14).adx
    strong_trend = adx > adx_threshold
    
    # OBV divergence
    obv = vbt.OBV.run(close, volume).obv
    obv_momentum = obv.diff(period_slow)
    
    # Funding rate analysis
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    extreme_funding_long = funding_rate > (funding_ma + funding_mult * funding_std)
    extreme_funding_short = funding_rate < (funding_ma - funding_mult * funding_std)
    
    # 4. Volatility-adaptive hysteresis calculation
    
    # Calculate volatility regime (using quantiles of ATR percentage)
    volatility_regime = atr_pct.rolling(50).rank() / 50
    
    # Dynamic hysteresis thresholds scaled to volatility
    # Wider bands during high volatility to prevent whipsaws
    hysteresis = 0.3 * (0.7 + volatility_regime * 1.8)
    
    # 5. Signal strength calculation
    
    # Calculate normalized signal strength
    signal_strength = pd.Series(0.0, index=df.index)
    
    # Trend component (EMA momentum, scaled by trend strength)
    ema_signal = ((ema_momentum / ema_slow).clip(-0.08, 0.08) * 40)
    signal_strength += ema_signal * (0.8 if is_btc else 1.0)
    
    # OBV confirmation
    obv_signal = (obv_momentum / obv).clip(-0.05, 0.05) * 20
    signal_strength += obv_signal * (1.1 if is_sol else 1.0)
    
    # Funding rate contrarian signals
    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[extreme_funding_long] = -1.8
    funding_signal[extreme_funding_short] = 1.8
    signal_strength += funding_signal * (0.9 if is_btc else 1.0)
    
    # 6. Position determination with continuous scaling using hysteresis
    
    # Initialize position series (starts neutral)
    position = pd.Series(0.0, index=df.index)
    
    # Hysteresis zones calculation
    upper_hysteresis = hysteresis
    lower_hysteresis = -hysteresis
    
    # Current position state tracking
    in_long_zone = pd.Series(False, index=df.index)
    in_short_zone = pd.Series(False, index=df.index)
    
    # Initialize with first signal
    if signal_strength.iloc[0] > upper_hysteresis.iloc[0]:
        in_long_zone.iloc[0] = True
    elif signal_strength.iloc[0] < lower_hysteresis.iloc[0]:
        in_short_zone.iloc[0] = True
    
    # State machine approach with hysteresis
    for i in range(1, len(signal_strength)):
        prev_signal = signal_strength.iloc[i-1]
        curr_signal = signal_strength.iloc[i]
        curr_upper = upper_hysteresis.iloc[i]
        curr_lower = lower_hysteresis.iloc[i]
        
        # Update state transitions with hysteresis
        if in_long_zone.iloc[i-1]:
            # Exiting long zone only when signal drops below hysteresis band
            if curr_signal < (prev_signal - curr_upper) and curr_signal < 0:
                in_long_zone.iloc[i] = False
                in_short_zone.iloc[i] = (curr_signal < curr_lower)
            else:
                in_long_zone.iloc[i] = True
                in_short_zone.iloc[i] = False
        elif in_short_zone.iloc[i-1]:
            # Exiting short zone only when signal rises above hysteresis band
            if curr_signal > (prev_signal + curr_upper) and curr_signal > 0:
                in_short_zone.iloc[i] = False
                in_long_zone.iloc[i] = (curr_signal > curr_upper)
            else:
                in_short_zone.iloc[i] = True
                in_long_zone.iloc[i] = False
        else:
            # Neutral zone - moving to long or short only when signal crosses threshold
            in_long_zone.iloc[i] = curr_signal > curr_upper
            in_short_zone.iloc[i] = curr_signal < curr_lower
    
    # Apply state to create initial position
    position = pd.Series(0.0, index=df.index)
    position[in_long_zone] = 1.0
    position[in_short_zone] = -1.0
    
    # 7. Signal strength-based position scaling (0-3x leverage)
    
    # Momentum strength for position sizing
    momentum_strength = signal_strength.abs() / hysteresis
    momentum_strength = momentum_strength.clip(0, 3.0)
    
    # Apply momentum scaling to position
    position = position * momentum_strength
    
    # 8. Risk management and enhancements
    
    # Reduce position during high volatility but apply asset-specific adjustment
    volatility_reduction = 1 - ((atr_pct / atr_pct.rolling(50).mean()) - 1).clip(0, 0.7) * volatility_factor
    position = position * volatility_reduction
    
    # Apply trend strength filter - only take full positions with strong trends
    strong_trend_factor = strong_trend.astype(float) * 0.3 + 0.7  # 0.7-1.0 range
    position = position * strong_trend_factor
    
    # 9. Minimum holding period enforcement (dramatically reduces fee drag)
    position_changed = position.diff().abs() > 0.3
    hold_mask = position_changed.rolling(min_hold_periods).sum() <= 0.0
    
    # Keep previous position during minimum hold period
    final_position = position.copy()
    for i in range(1, len(position)):
        if hold_mask.iloc[i] and i >= min_hold_periods:
            final_position.iloc[i] = final_position.iloc[i-1]
    
    # 10. Additional BTC-specific improvements
    
    if is_btc:
        # Reduce BTC sensitivity to minor fluctuations in trending markets
        btc_trending_up = ema_fast > ema_slow
        btc_trending_down = ema_fast < ema_slow
        
        # Boost BTC positions during strong trending conditions
        strong_btc_trend = (btc_trending_up & (signal_strength > 0.5)) | (btc_trending_down & (signal_strength < -0.5))
        final_position[strong_btc_trend] = final_position[strong_btc_trend] * 1.3
        
        # Reduce whipsaws in BTC during moderate volatility
        moderate_vol = (atr_pct > 0.01) & (atr_pct < 0.025)
        final_position[moderate_vol] = final_position[moderate_vol] * 0.85
    
    # 11. Final position adjustments
    
    # Apply asset-specific trend factor
    final_position = final_position * trend_factor
    
    # Final smoothing to reduce noise
    final_position = final_position.ewm(span=2).mean()
    
    # Enforce leverage limits
    final_position = final_position.clip(-3.0, 3.0)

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