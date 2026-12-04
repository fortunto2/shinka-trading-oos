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
    Calculate optimized volume and funding rate driven position signals with
    enhanced asset-specific tuning for improved cross-portfolio performance.
    
    This enhanced strategy features:
    1. Stricter OBV divergence detection with dynamic confirmation thresholds
    2. Adaptive funding rate bands incorporating market phase detection
    3. Volatility-tuned EMA system for momentum confirmation
    4. Multi-tier signal confidence scoring system
    5. SOL-specific risk management with dynamic trend filtering
    6. Optimized trade duration parameters to reduce fees
    
    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # Volatility profile analysis
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()
    
    # Asset-specific parameter tuning
    if avg_atr_pct < 0.018:  # Bitcoin parameters
        asset_params = {
            'divergence_period': 42, 
            'price_range_threshold': 0.028,
            'holding_period': 28,
            'base_threshold': 0.45,
            'vol_factor': 0.85
        }
    elif avg_atr_pct < 0.026:  # Ethereum parameters
        asset_params = {
            'divergence_period': 34,
            'price_range_threshold': 0.022,
            'holding_period': 20,
            'base_threshold': 0.38,
            'vol_factor': 0.92
        }
    else:  # Solana parameters
        asset_params = {
            'divergence_period': 24,
            'price_range_threshold': 0.017,
            'holding_period': 14,
            'base_threshold': 0.32,
            'vol_factor': 1.15
        }
    
    # 1. Enhanced Volume Flow Analysis
    obv = vbt.OBV.run(close, volume).obv
    obv_period = asset_params['divergence_period']
    
    # OBV slope calculations
    obv_normalized = obv / close  # Volume intensity adjustment
    obv_roc = obv_normalized.pct_change(periods=obv_period) 
    
    # Price ROC for divergence detection
    price_roc = close.pct_change(periods=obv_period)
    
    # Enhanced divergence signals with intensity weighting
    bullish_div = (
        (obv_roc > price_roc) & 
        (price_roc < -asset_params['price_range_threshold']) & 
        (obv_normalized > obv_normalized.ewm(span=14).mean())
    )
    
    bearish_div = (
        (obv_roc < price_roc) & 
        (price_roc > asset_params['price_range_threshold']) & 
        (obv_normalized < obv_normalized.ewm(span=14).mean())
    )
    
    # Volume magnitude analysis
    volume_zscore = (volume - volume.rolling(40).mean()) / volume.rolling(40).std()
    vol_intensity = volume_zscore.clip(-2, 2) / 2.0  # Convert to -1 to +1 scale
    
    # 2. Market Phase-Adaptive Funding Rate Analysis
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    
    # Volatility-adjusted bands with wider thresholds in trending markets
    trend_factor = (atr_pct / atr_pct.rolling(50).mean()).clip(0.7, 1.3)
    long_threshold = funding_ma + 2.6 * funding_std * trend_factor
    short_threshold = funding_ma - 2.6 * funding_std * trend_factor
    
    # Extreme funding signals
    funding_extreme_long = funding_rate > long_threshold
    funding_extreme_short = funding_rate < short_threshold
    
    # Funding divergence signals
    funding_divergence = (funding_rate / close - (funding_rate / close).shift(24)) < 0
    funding_bullish = funding_divergence & (funding_rate < 0)
    funding_bearish = funding_divergence & (funding_rate > 0)
    
    # 3. Momentum Framework with Adaptive Moving Averages
    volatility_window = int(50 * (1 + 0.5 * (avg_atr_pct - 0.015) / 0.015))
    volatility_window = max(20, min(volatility_window, 80))
    
    ema_fast = close.ewm(span=9).mean()
    ema_medium = close.ewm(span=21).mean()
    ema_slow = close.ewm(span=volatility_window).mean()  # Volatility-adjusted length
    
    # Multi-timeframe momentum signals
    trend_strength = (ema_fast - ema_slow) / (ema_slow * atr_pct.clip(0.01, 0.1))
    trend_strength_normalized = trend_strength / trend_strength.rolling(50).std()
    
    momentum_shift = np.sign(trend_strength_normalized) * \
                     np.log1p(np.abs(trend_strength_normalized.clip(-5, 5)))
    momentum_strength = 0.8 / (1 + np.exp(-2 * momentum_shift))
    
    # 4. Multi-Tier Signal Integration
    base_signal = pd.Series(0.0, index=df.index)
    
    # Divergence signals (high conviction)
    base_signal[bullish_div] += 1.25
    base_signal[bearish_div] -= 1.25
    
    # Funding extremes (medium conviction)
    base_signal[funding_extreme_short] += 1.0
    base_signal[funding_extreme_long] -= 1.0
    
    # Momentum generation signals
    momentum_long = (ema_fast > ema_medium) & (ema_medium > ema_slow) & (momentum_strength > 0.2)
    momentum_short = (ema_fast < ema_medium) & (ema_medium < ema_slow) & (momentum_strength < -0.2)
    
    base_signal[momentum_long] += 2.0
    base_signal[momentum_short] -= 2.0
    
    # Add volume intensity multiplier - increases conviction
    signal_multiplier = 1.0 + 0.5 * vol_intensity
    base_signal = base_signal * signal_multiplier
    
    # Combine with momentum strength
    combined_signal = base_signal * (1.2 + momentum_strength.abs())
    
    # 5. Position Construction with Adaptive Volatility Zones
    position = pd.Series(0.0, index=df.index)
    
    # Volatility regime detection
    vol_env = atr_pct.rolling(50).rank(pct=True)
    low_vol = vol_env < 0.3
    high_vol = vol_env > 0.7
    
    # Dynamic thresholds based on volatility regime
    main_threshold = asset_params['base_threshold']
    strong_zone = asset_params['base_threshold'] * 1.8
    weak_zone = asset_params['base_threshold'] * 0.5
    
    # High volatility adjustments
    strong_zone[high_vol] *= 1.3
    main_threshold[high_vol] *= 1.4
    
    # Position allocation by signal strength
    position[combined_signal > strong_zone] = 3.0
    position[(combined_signal > main_threshold) & (combined_signal <= strong_zone)] = 1.8
    position[(combined_signal > weak_zone) & (combined_signal <= main_threshold)] = 1.0
    position[(combined_signal >= -weak_zone) & (combined_signal <= weak_zone)] = 0
    position[(combined_signal < -weak_zone) & (combined_signal >= -main_threshold)] = -1.0
    position[(combined_signal < -main_threshold) & (combined_signal >= -strong_zone)] = -1.8
    position[combined_signal <= -strong_zone] = -3.0
    
    # 6. SOL-Specific Risk Management
    if avg_atr_pct >= 0.03:  # Only apply to SOL
        # Prevent counter-trend positions in strong markets
        strong_uptrend = (momentum_strength > 0.35) & (ema_fast > ema_fast.shift(5) * 1.015)
        strong_downtrend = (momentum_strength < -0.35) & (ema_fast < ema_fast.shift(5) * 0.985)
        
        position[strong_uptrend & (position < 0)] *= 0.4
        position[strong_downtrend & (position > 0)] *= 0.4
        
        # Extreme volatility reduction
        vol_spike = atr_pct > atr_pct.rolling(50).mean() * 1.8
        position[vol_spike] = position[vol_spike] * 0.65
    
    # 7. Trade Duration Optimization
    position = position.ewm(span=4).mean()  # Smooth position transitions
    position = position.clip(-3.0, 3.0)  # Ensure leverage limits
    
    # Minimum holding period enforcement
    position_change = position.diff().abs() > 0.75
    hold_min_period = asset_params['holding_period']
    hold_mask = position_change.rolling(hold_min_period).sum() > 0
    position = position.where(hold_mask, position.shift(1))
    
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