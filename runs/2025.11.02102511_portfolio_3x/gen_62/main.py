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

    # VectorBT for fast technical indicators
    import vectorbt as vbt

    # Volatility stability factor (primary weighting)
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    vol_factor = atr_pct.rolling(50).quantile(0.8) / np.maximum(atr_pct, 0.001)
    vol_stable = vol_factor.clip(0.5, 2.0)  # Stabilize volatility impact

    # Trend Strength Filter using ADX for quality trend detection
    adx = vbt.ADX.run(high, low, close, window=14)
    trend_strength = adx.adx > 25  # Only consider strong trends (ADX > 25)

    # Multi-timeframe trend alignment for continuation factor
    ema_long = close.ewm(span=50).mean()
    trend_aligned = ((ema_short > ema_medium) & (ema_medium > ema_long)) | ((ema_short < ema_medium) & (ema_medium < ema_long))
    trend_continuation_factor = np.where(trend_aligned, 1.2, 1.0)

    # Factor 1: Momentum Convergence ====================================================================
    momentum = (0.7 * close.pct_change(5) + 0.3 * close.pct_change(12))
    mom_score = momentum.rolling(10).mean().rank(pct=True) * 100

    # Factor 2: Volume Power =============================================================================
    vol_ma = volume.rolling(20).mean()
    vol_power = volume / vol_ma
    obv = vbt.OBV.run(close, volume).obv.diff(3)
    obv_score = np.tanh(obv / (vol_ma * 0.1)) * 50  # Normalize OBV scale
    volume_score = np.clip(vol_power + obv_score, 0, 100)

    # Factor 3: Primary Trend Strength ===================================================================
    ema_short = close.ewm(span=8).mean()
    ema_medium = close.ewm(span=21).mean()
    ema_diff = (ema_short - ema_medium) / close
    ema_divergence = ema_diff * 5000  # Magnify for scoring
    trend_score = np.tanh(ema_divergence) * 100

    # Factor 4: Volatility Prediction ====================================================================
    bb = vbt.BBANDS.run(close, window=20, alpha=2)
    bb_proximity = np.clip((close - bb.middle) / (bb.upper - bb.lower), -1, 1) * 100
    volatility_score = bb_proximity * -1  # Inverse relationship

    # Combined Adaptive Score Calculation ================================================================
    score_matrix = pd.DataFrame({
        'Momentum': mom_score * vol_stable,
        'Volume': volume_score,
        'Trend': trend_score,
        'Volatility': volatility_score * (1/vol_stable)
    })

    # Enhanced volatility-adaptive scoring weights based on market regime
    high_volatility_regime = vol_stable > 1.2
    low_volatility_regime = vol_stable < 0.8

    weights = pd.DataFrame({
        'Momentum': np.where(high_volatility_regime, 0.15, np.where(low_volatility_regime, 0.30, 0.20)),
        'Volume': np.where(high_volatility_regime, 0.30, np.where(low_volatility_regime, 0.15, 0.20)),
        'Trend': np.where(high_volatility_regime, 0.35, np.where(low_volatility_regime, 0.40, 0.35)),
        'Volatility': np.where(high_volatility_regime, 0.20, np.where(low_volatility_regime, 0.15, 0.25))
    }, index=score_matrix.index)

    # Final normalized score (0-150 scale)
    raw_conviction = (score_matrix * weights).sum(axis=1)
    conviction = (raw_conviction - raw_conviction.rolling(50).min())
    conviction /= (raw_conviction.rolling(50).max() - raw_conviction.rolling(50).min() + 1e-5)
    conviction = conviction * 150 - 25  # Convert to -25 to 125 range

    # Apply trend strength filter to conviction
    conviction = conviction * np.where(trend_strength, 1.0, 0.7)

    # Position Mapping ===================================================================================
    position = pd.Series(np.nan, index=close.index)

    # Enhanced Pre-crash protection using volatility expansion
    atr_expansion = atr_pct > atr_pct.rolling(20).mean() * 1.5  # Volatility spike detection

    # FULL LEVERAGE ZONES: Triple confirmation required with trend continuation boost
    full_leverage_long = (conviction > 100) & trend_strength
    full_leverage_short = (conviction < -30) & trend_strength
    position[full_leverage_long] = MAX_LEVERAGE * trend_continuation_factor[full_leverage_long]
    position[full_leverage_short] = -MAX_LEVERAGE * trend_continuation_factor[full_leverage_short]

    # MODERATE LEVERAGE: Strong but not extreme signals
    position[(conviction > 70) & (conviction <= 100)] = MAX_LEVERAGE * 0.75
    position[(conviction < -15) & (conviction >= -30)] = -MAX_LEVERAGE * 0.75

    # MILD LEVERAGE: Directional bias only
    position[(conviction > 50) & (conviction <= 70)] = MAX_LEVERAGE * 0.4
    position[(conviction < 0) & (conviction >= -15)] = -MAX_LEVERAGE * 0.4

    # Pre-crash protection using RSI+OBV divergence and volatility expansion
    rsi = vbt.RSI.run(close, window=14).rsi
    rsi_divergence = (rsi > 70) & (obv < 0)  # Overbought with distribution
    position[rsi_divergence & (position > 0)] = MAX_LEVERAGE * 0.25
    position[rsi_divergence & atr_expansion & (position > 0)] = MAX_LEVERAGE * 0.1  # Extra protection during vol expansion

    rsi_divergence_bear = (rsi < 30) & (obv > 0)  # Oversold with accumulation
    position[rsi_divergence_bear & (position < 0)] = -MAX_LEVERAGE * 0.25
    position[rsi_divergence_bear & atr_expansion & (position < 0)] = -MAX_LEVERAGE * 0.1  # Extra protection during vol expansion

    # Smart forward-fill hysteresis with funding rate override
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Aggressive contrarian signals at extremes with trend strength consideration
        position[(funding > 0.0002) & (position >= 0) & ~trend_strength] = -MAX_LEVERAGE * 0.9
        position[(funding < -0.0002) & (position <= 0) & ~trend_strength] = MAX_LEVERAGE * 0.9

    # Fill neutral gaps
    position = position.fillna(method='ffill').fillna(0)

    # Volatility scaling with enhanced protection during expansion
    vol_scaling_factor = np.minimum(1.0, 1 / np.maximum(vol_factor, 0.7))
    position = position * vol_scaling_factor * np.where(atr_expansion, 0.8, 1.0)  # Reduce leverage during vol spikes
    position = position.clip(-MAX_LEVERAGE, MAX_LEVERAGE)

    # Minimum 18-bar holding period per position for fee efficiency
    position_stable = position.rolling(18, min_periods=1).median()

    return position_stable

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