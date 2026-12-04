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


def hurst_exponent(ts):
    """Calculate Hurst exponent to determine if series is trending, mean-reverting or random."""
    lags = range(2, min(100, len(ts)//3))
    if len(lags) < 2:
        return 0.5
        
    tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
    tau = np.array(tau)
    lags = np.array(lags)
    
    # Remove zeros and infinities
    valid_idx = (tau > 0) & (lags > 0)
    if np.sum(valid_idx) < 2:
        return 0.5
        
    tau = tau[valid_idx]
    lags = lags[valid_idx]
    
    log_tau = np.log(tau)
    log_lags = np.log(lags)
    
    # Fit linear regression
    slope = np.polyfit(log_lags, log_tau, 1)[0]
    hurst = slope * 0.5
    return hurst


def calculate_simple_signals(df: pd.DataFrame) -> pd.Series:
    """
    Calculate adaptive momentum composite position signal.

    This strategy focuses on:
    1. Multi-indicator momentum scoring system
    2. Volatility-adjusted position sizing
    3. Regime detection using Hurst exponent
    4. Asset-specific parameter optimization
    5. Dynamic hysteresis bands

    Returns position target from -3.0 to +3.0
    """
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']
    funding_rate = df['funding_rate']

    # 1. Calculate asset volatility profile to determine appropriate parameters
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    avg_atr_pct = atr_pct.mean()

    # Determine asset type based on volatility profile
    is_btc = avg_atr_pct < 0.02
    is_eth = (avg_atr_pct >= 0.02) & (avg_atr_pct < 0.03)
    is_sol = avg_atr_pct >= 0.03

    # Set asset-specific parameters
    if is_btc:
        # BTC parameters (less volatile, needs less sensitive signals)
        rsi_window = 14
        macd_fast = 12
        macd_slow = 26
        momentum_smoothing = 10
        hysteresis_base = 0.4
        min_hold_period = 20
    elif is_eth:
        # ETH parameters (medium volatility)
        rsi_window = 12
        macd_fast = 10
        macd_slow = 22
        momentum_smoothing = 8
        hysteresis_base = 0.35
        min_hold_period = 15
    else:  # SOL
        # SOL parameters (more volatile, needs more responsive signals)
        rsi_window = 10
        macd_fast = 8
        macd_slow = 18
        momentum_smoothing = 6
        hysteresis_base = 0.3
        min_hold_period = 10

    # 2. Multi-indicator momentum scoring system
    
    # RSI momentum component
    rsi = vbt.RSI.run(close, window=rsi_window).rsi
    rsi_score = (rsi - 50) / 50  # Normalize to -1 to 1 range
    
    # MACD momentum component
    macd_obj = vbt.MACD.run(close, macd_fast, macd_slow, 9)
    macd_line = macd_obj.macd
    macd_signal = macd_obj.signal
    macd_hist = macd_obj.hist
    
    # Normalize MACD histogram to z-score for consistency across assets
    macd_zscore = (macd_hist - macd_hist.rolling(50).mean()) / macd_hist.rolling(50).std().replace(0, 1)
    
    # Price slope momentum component
    price_returns = close.pct_change()
    price_momentum = price_returns.rolling(momentum_smoothing).mean()
    price_momentum_zscore = (price_momentum - price_momentum.rolling(50).mean()) / price_momentum.rolling(50).std().replace(0, 1)
    
    # Composite momentum score (weighted average)
    momentum_score = (rsi_score * 0.4 + macd_zscore * 0.4 + price_momentum_zscore * 0.2).clip(-3, 3)
    
    # 3. Regime detection using Hurst exponent
    hurst_values = pd.Series(0.5, index=close.index)
    for i in range(50, len(close), 10):
        end_idx = min(i+10, len(close))
        if i >= 100:
            h_val = hurst_exponent(close.iloc[i-100:i].values)
            hurst_values.iloc[i:end_idx] = h_val
    
    # Identify trending (H>0.6) vs mean-reverting (H<0.4) regimes
    trending_regime = hurst_values > 0.6
    mean_reverting_regime = hurst_values < 0.4
    
    # 4. Funding rate analysis with regime adjustment
    funding_ma = funding_rate.rolling(24).mean()
    funding_std = funding_rate.rolling(24).std()
    
    # Adjust funding signal strength based on regime
    funding_mult = pd.Series(1.0, index=df.index)
    funding_mult[trending_regime] = 0.7  # Reduce funding signal in trending markets
    funding_mult[mean_reverting_regime] = 1.3  # Enhance funding signal in mean-reverting markets
    
    extreme_funding_long = funding_rate > (funding_ma + 2.5 * funding_std)
    extreme_funding_short = funding_rate < (funding_ma - 2.5 * funding_std)
    
    # 5. Volume confirmation
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(20)
    obv_slope_zscore = (obv_slope - obv_slope.rolling(50).mean()) / obv_slope.rolling(50).std().replace(0, 1)
    
    # Volume confirmation signal
    volume_confirmation = pd.Series(0.0, index=df.index)
    volume_confirmation[obv_slope_zscore > 1.0] = 1.0
    volume_confirmation[obv_slope_zscore < -1.0] = -1.0
    
    # 6. Dynamic hysteresis bands based on volatility
    vol_regime = pd.Series(0, index=df.index)
    vol_regime[atr_pct > atr_pct.rolling(50).quantile(0.7)] = 1  # High volatility
    vol_regime[atr_pct < atr_pct.rolling(50).quantile(0.3)] = -1  # Low volatility
    
    # Adjust hysteresis width based on volatility regime
    hysteresis_width = pd.Series(hysteresis_base, index=df.index)
    hysteresis_width[vol_regime == 1] = hysteresis_base * 1.5  # Wider bands in high vol
    hysteresis_width[vol_regime == -1] = hysteresis_base * 0.7  # Narrower bands in low vol
    
    # 7. Position calculation with multiple signal components
    
    # Base momentum signal
    base_signal = momentum_score.copy()
    
    # Add funding rate contrarian signal
    funding_signal = pd.Series(0.0, index=df.index)
    funding_signal[extreme_funding_long] = -1.0 * funding_mult
    funding_signal[extreme_funding_short] = 1.0 * funding_mult
    base_signal = base_signal + funding_signal * 0.5
    
    # Add volume confirmation
    base_signal = base_signal + volume_confirmation * 0.3
    
    # Apply smoothing
    base_signal = base_signal.ewm(span=5).mean()
    
    # 8. Position determination with dynamic thresholds
    position = pd.Series(0.0, index=df.index)
    
    # Adaptive thresholds based on volatility
    strong_threshold = hysteresis_width * 2.0
    moderate_threshold = hysteresis_width
    
    # Position assignment
    strong_long = base_signal > strong_threshold
    moderate_long = (base_signal > moderate_threshold) & (base_signal <= strong_threshold)
    moderate_short = (base_signal < -moderate_threshold) & (base_signal >= -strong_threshold)
    strong_short = base_signal < -strong_threshold
    
    position[strong_long] = 3.0
    position[moderate_long] = 2.0
    position[moderate_short] = -2.0
    position[strong_short] = -3.0
    
    # In neutral zone, hold previous position
    neutral_zone = (base_signal >= -moderate_threshold) & (base_signal <= moderate_threshold)
    position[neutral_zone] = np.nan
    position = position.fillna(method='ffill').fillna(0.0)
    
    # 9. Risk management adjustments
    
    # Volatility-based position sizing
    vol_scaling = 1 - (atr_pct / atr_pct.rolling(50).quantile(0.9)).clip(0, 0.5)
    position = position * vol_scaling
    
    # Enhance positions in trending regimes
    regime_boost = pd.Series(1.0, index=df.index)
    regime_boost[trending_regime & (position.abs() > 0)] = 1.2
    position = position * regime_boost
    
    # Reduce positions in mean-reverting regimes when momentum is weak
    regime_dampen = pd.Series(1.0, index=df.index)
    weak_momentum = momentum_score.abs() < 0.5
    regime_dampen[mean_reverting_regime & weak_momentum] = 0.7
    position = position * regime_dampen
    
    # Asset-specific adjustments
    if is_sol:
        # Extra protection for SOL's high volatility
        extreme_vol = atr_pct > atr_pct.rolling(50).quantile(0.95)
        position[extreme_vol] = position[extreme_vol] * 0.6
        
        # Prevent trading against strong trends
        ema_fast = close.ewm(span=5).mean()
        ema_slow = close.ewm(span=20).mean()
        strong_trend_up = ema_fast > ema_slow * 1.02
        strong_trend_down = ema_fast < ema_slow * 0.98
        
        position[strong_trend_up & (position < 0)] = position[strong_trend_up & (position < 0)] * 0.3
        position[strong_trend_down & (position > 0)] = position[strong_trend_down & (position > 0)] * 0.3
    
    # 10. Minimum holding period enforcement
    position_change = position.diff().abs() > 0.2
    recent_change = position_change.rolling(min_hold_period).sum() > 0
    position = position.where(recent_change, position.shift(1))
    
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