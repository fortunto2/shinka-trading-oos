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

    # 1. Market Regime Classification ========================================
    # Determine current market conditions to adapt our strategy
    atr = vbt.ATR.run(high, low, close, window=14).atr
    atr_pct = atr / close
    volatility_regime = atr_pct.rolling(50).quantile(0.7)
    
    # Trend strength measurement
    ema_8 = close.ewm(span=8).mean()
    ema_21 = close.ewm(span=21).mean()
    trend_strength = abs((ema_8 - ema_21) / close).rolling(20).mean()
    
    # Classify market regime
    high_vol = volatility_regime > volatility_regime.quantile(0.6)
    strong_trend = trend_strength > trend_strength.quantile(0.6)
    
    # 2. Multi-Factor Conviction Scoring =====================================
    # Each factor is normalized to 0-100 scale independently
    
    # Factor A: Momentum (Multiple timeframes combined)
    mom_5 = close.pct_change(5)
    mom_12 = close.pct_change(12)
    momentum_raw = (0.6 * mom_5 + 0.4 * mom_12).rolling(3).mean()
    momentum_score = (momentum_raw.rank(pct=True) * 100).fillna(50)
    
    # Factor B: Volume & Order Flow
    vol_ma = volume.rolling(20).mean()
    vol_ratio = volume / vol_ma
    obv = vbt.OBV.run(close, volume).obv
    obv_slope = obv.diff(5) / (vol_ma * 0.01)  # Normalized OBV change
    volume_score = ((vol_ratio.rank(pct=True) * 50) + 
                   (obv_slope.rank(pct=True) * 50)).fillna(50)
    
    # Factor C: Trend Strength & Consistency
    ema_diff = (ema_8 - ema_21) / close
    trend_consistency = (ema_diff > 0).rolling(10).sum() / 10  # How often trend is up
    trend_score = (ema_diff.rank(pct=True) * 70 + 
                  trend_consistency.rank(pct=True) * 30).fillna(50)
    
    # Factor D: Volatility Positioning
    bb = vbt.BBANDS.run(close, window=20, alpha=2)
    bb_position = (close - bb.lower) / (bb.upper - bb.lower)  # 0-1 scale
    volatility_score = ((1 - bb_position).rank(pct=True) * 100).fillna(50)  # Inverse
    
    # Factor E: Mean Reversion Signal
    z_score = (close - close.rolling(20).mean()) / close.rolling(20).std()
    mean_reversion_score = ((-z_score).rank(pct=True) * 100).fillna(50)
    
    # 3. Dynamic Factor Weighting Based on Market Regime =====================
    base_weights = {
        'momentum': 0.2,
        'volume': 0.15,
        'trend': 0.3,
        'volatility': 0.2,
        'mean_reversion': 0.15
    }
    
    # Adjust weights based on market conditions
    if high_vol.iloc[-1] and not strong_trend.iloc[-1]:
        # High volatility, weak trend -> favor mean reversion and volume
        weights = {
            'momentum': 0.1,
            'volume': 0.25,
            'trend': 0.15,
            'volatility': 0.2,
            'mean_reversion': 0.3
        }
    elif strong_trend.iloc[-1] and not high_vol.iloc[-1]:
        # Strong trend, low volatility -> favor trend and momentum
        weights = {
            'momentum': 0.3,
            'volume': 0.1,
            'trend': 0.4,
            'volatility': 0.1,
            'mean_reversion': 0.1
        }
    else:
        # Default or mixed conditions
        weights = base_weights
    
    # Apply weights to create composite score
    conviction_raw = (
        momentum_score * weights['momentum'] +
        volume_score * weights['volume'] +
        trend_score * weights['trend'] +
        volatility_score * weights['volatility'] +
        mean_reversion_score * weights['mean_reversion']
    )
    
    # Normalize conviction score to -100 to 100 range
    conviction_normalized = (conviction_raw - 50) * 2  # Center around 0
    
    # 4. Non-linear Position Mapping =========================================
    # Map conviction score to position using sigmoid-like transformation
    def map_position(conviction):
        # Cap extreme values
        c = np.clip(conviction, -100, 100)
        
        # Non-linear mapping with higher sensitivity around zero
        # This allows for more aggressive positioning when conviction is high
        scaled = c / 25  # Scale for sigmoid
        sigmoid = 1 / (1 + np.exp(-scaled))
        position = (sigmoid - 0.5) * 2 * MAX_LEVERAGE  # Scale to -3 to 3
        
        return position
    
    position = pd.Series(index=close.index)
    for i in range(len(conviction_normalized)):
        position.iloc[i] = map_position(conviction_normalized.iloc[i])
    
    # 5. Adaptive Volatility Scaling =========================================
    # Scale positions based on current volatility relative to historical
    vol_ratio_current = atr_pct / atr_pct.rolling(50).mean()
    vol_scale = np.maximum(0.5, 1 - (vol_ratio_current - 1))  # Reduce in high vol
    position = position * vol_scale
    
    # Additional scaling during extreme volatility
    extreme_vol = vol_ratio_current > vol_ratio_current.quantile(0.95)
    position[extreme_vol] = position[extreme_vol] * 0.7
    
    # 6. Funding Rate Adjustment =============================================
    if 'funding_rate' in df.columns:
        funding = df['funding_rate']
        # Strong contrarian signal at extremes
        extreme_long = funding > funding.rolling(48).quantile(0.95)
        extreme_short = funding < funding.rolling(48).quantile(0.05)
        
        # Reduce long positions when funding is extremely positive
        position[extreme_long & (position > 0)] *= 0.5
        position[extreme_long & (position <= 0)] = -MAX_LEVERAGE * 0.8
        
        # Reduce short positions when funding is extremely negative
        position[extreme_short & (position < 0)] *= 0.5
        position[extreme_short & (position >= 0)] = MAX_LEVERAGE * 0.8
    
    # 7. Position Smoothing ==================================================
    # Apply light smoothing to reduce unnecessary flips
    position = position.rolling(3, min_periods=1).mean()
    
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