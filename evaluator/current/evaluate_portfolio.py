"""
Multi-asset portfolio evaluator for crypto futures trading strategies.

Tests portfolio strategy on full 3-month period containing diverse market states:
- Bull markets (Aug 1 - Oct 9, 2024)
- Crash periods (Oct 10 - Oct 25, 2024)

Fitness function: Calmar Ratio (APR / Max Drawdown)
Target: 100-1000% annual returns with controlled risk

Portfolio metrics:
- Calmar Ratio (primary fitness: APR / MaxDD)
- Annual return % (APR)
- Max drawdown (risk control)
- Sharpe ratio (risk-adjusted returns)
- Correlation benefits (volatility reduction from diversification)
- Per-asset Sharpe contribution
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import vectorbt as vbt

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shinka.core import run_shinka_eval
from data_loader import fetch_multi_asset_futures_data


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Calculate Sharpe ratio from returns."""
    if len(returns) == 0 or returns.std() == 0:
        return 0.0

    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) == 0 or returns.std() == 0:
        return 0.0

    annualization_factor = np.sqrt(24 * 365)
    mean_return = returns.mean()
    std_return = returns.std()
    sharpe = (mean_return - risk_free_rate) / std_return * annualization_factor

    return float(sharpe)


def calculate_max_drawdown(portfolio_values: pd.Series) -> float:
    """Calculate maximum drawdown from portfolio values."""
    if len(portfolio_values) == 0:
        return 0.0

    running_max = portfolio_values.expanding().max()
    drawdown = (portfolio_values - running_max) / running_max
    max_dd = drawdown.min()

    return float(max_dd)


def calculate_portfolio_metrics(
    results: Dict[str, pd.DataFrame],
    weights: Dict[str, float] = None
) -> Dict[str, float]:
    """
    Calculate portfolio-level metrics from multi-asset results.

    Args:
        results: Dict of {asset_name: result_df} from run_experiment()
        weights: Capital allocation weights (default: BTC 40%, ETH 40%, SOL 20%)

    Returns:
        Dict with portfolio metrics
    """
    if weights is None:
        weights = {'BTC': 0.40, 'ETH': 0.40, 'SOL': 0.20}

    # Combine portfolio values with weights
    portfolio_value = None
    for asset, df in results.items():
        asset_value = df['portfolio_value'] * weights[asset]
        if portfolio_value is None:
            portfolio_value = asset_value
        else:
            portfolio_value = portfolio_value + asset_value

    # Portfolio-level returns
    portfolio_returns = portfolio_value.pct_change().fillna(0)

    # Asset returns for correlation analysis
    asset_returns = {}
    for asset, df in results.items():
        asset_returns[asset] = df['returns'].fillna(0)

    # Calculate correlations
    btc_ret = asset_returns['BTC']
    eth_ret = asset_returns['ETH']
    sol_ret = asset_returns['SOL']

    corr_btc_eth = btc_ret.corr(eth_ret)
    corr_btc_sol = btc_ret.corr(sol_ret)
    corr_eth_sol = eth_ret.corr(sol_ret)
    avg_correlation = (corr_btc_eth + corr_btc_sol + corr_eth_sol) / 3

    # Diversification benefit
    # Compare portfolio volatility vs weighted sum of individual volatilities
    weighted_vol = (
        weights['BTC'] * btc_ret.std() +
        weights['ETH'] * eth_ret.std() +
        weights['SOL'] * sol_ret.std()
    )
    portfolio_vol = portfolio_returns.std()
    correlation_benefit_pct = ((weighted_vol - portfolio_vol) / weighted_vol * 100) if weighted_vol > 0 else 0

    # Portfolio Sharpe
    portfolio_sharpe = calculate_sharpe_ratio(portfolio_returns)

    # Portfolio max drawdown
    portfolio_max_dd = calculate_max_drawdown(portfolio_value)

    # Per-asset Sharpe
    asset_sharpes = {}
    for asset, df in results.items():
        asset_sharpes[asset] = calculate_sharpe_ratio(df['returns'])

    # Total return
    initial_value = portfolio_value.iloc[0]
    final_value = portfolio_value.iloc[-1]
    total_return_pct = ((final_value - initial_value) / initial_value * 100) if initial_value > 0 else 0

    # Annualized return
    hours = len(portfolio_value)
    years = hours / (24 * 365)
    annual_return_pct = (((final_value / initial_value) ** (1 / years)) - 1) * 100 if years > 0 else 0

    # Win rate
    wins = (portfolio_returns > 0).sum()
    total_periods = len(portfolio_returns)
    win_rate = (wins / total_periods * 100) if total_periods > 0 else 0

    return {
        # Portfolio-level metrics (grouped)
        'portfolio_sharpe': portfolio_sharpe,
        'portfolio_max_dd_pct': portfolio_max_dd * 100,
        'portfolio_total_return_pct': total_return_pct,
        'portfolio_annual_return_pct': annual_return_pct,
        'portfolio_win_rate_pct': win_rate,
        'portfolio_volatility_pct': portfolio_vol * 100 * np.sqrt(24 * 365),

        # Per-asset Sharpe (will be restructured in final output)
        'assets_btc_sharpe': asset_sharpes['BTC'],
        'assets_eth_sharpe': asset_sharpes['ETH'],
        'assets_sol_sharpe': asset_sharpes['SOL'],

        # Diversification metrics (grouped)
        'diversification_avg_correlation': avg_correlation,
        'diversification_correlation_benefit_pct': correlation_benefit_pct,
    }


def evaluate_portfolio_period(
    program_path: str,
    data: Dict[str, pd.DataFrame],
    period_name: str,
) -> tuple[Dict[str, float], Dict[str, pd.DataFrame]]:
    """
    Evaluate portfolio strategy on a specific period.

    Args:
        program_path: Path to strategy program (initial_portfolio.py)
        data: Dict of {asset_name: DataFrame} with OHLCV + funding data
        period_name: Name of period (e.g., "BULL", "CRASH")

    Returns:
        Tuple of (metrics_dict, results_dict)
    """
    # Dynamically import the strategy module
    sys.path.insert(0, str(Path(program_path).parent))
    module_name = Path(program_path).stem

    spec = importlib.util.spec_from_file_location(module_name, program_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Run portfolio experiment
    print(f"\n{'='*80}")
    print(f"Running {period_name} period backtest...")
    print(f"{'='*80}")

    results = module.run_experiment(data)

    # Calculate portfolio metrics
    metrics = calculate_portfolio_metrics(results)

    # Add period info
    metrics['period'] = period_name
    metrics['num_candles'] = len(list(results.values())[0])

    # Calculate market returns for each asset (add to asset-specific dict)
    for asset, df in data.items():
        asset_lower = asset.lower()
        if f'assets_{asset_lower}' not in metrics:
            metrics[f'assets_{asset_lower}'] = {}

        initial_price = df['close'].iloc[0]
        final_price = df['close'].iloc[-1]
        market_return = ((final_price - initial_price) / initial_price * 100)
        metrics[f'assets_{asset_lower}']['market_return_pct'] = market_return

    # Extract VectorBT stats for each asset
    print(f"\n{'='*80}")
    print(f"PER-ASSET STATISTICS (VectorBT)")
    print(f"{'='*80}")

    import vectorbt as vbt

    for asset_name, result_df in results.items():
        print(f"\n📊 {asset_name} Statistics:")
        print(f"  {'-'*76}")

        # Recreate portfolio from results to get stats
        # We need to reconstruct the portfolio object
        weight = {'BTC': 0.40, 'ETH': 0.40, 'SOL': 0.20}[asset_name]
        init_cash = 10000.0 * weight

        # Get position target and convert to orders
        position_target = result_df['position_target']
        orders = position_target / 3.0  # MAX_LEVERAGE = 3.0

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

        weighted_fee = 0.00032  # 0.032% (60% maker 0.02%, 40% taker 0.05%)

        slippage_map = {
            'BTC': 0.00015,  # 0.015%
            'ETH': 0.00026,  # 0.026%
            'SOL': 0.00044,  # 0.044%
        }
        asset_slippage = slippage_map.get(asset_name, 0.0003)

        portfolio = vbt.Portfolio.from_orders(
            close=result_df['close'],
            size=orders,
            size_type='targetpercent',
            fees=weighted_fee,
            slippage=asset_slippage,
            init_cash=init_cash,
            freq='1h',
            direction='both'
        )

        # Get stats
        stats = portfolio.stats()

        # Print important stats only
        important_stats = [
            'Total Trades',
            'Win Rate [%]',
            'Profit Factor',
            'Expectancy',
            'Total Fees Paid',
            'Max Drawdown Duration',
            'Best Trade [%]',
            'Worst Trade [%]',
            'Avg Winning Trade [%]',
            'Avg Losing Trade [%]',
            'Calmar Ratio',
            'Omega Ratio',
            'Sortino Ratio',
        ]

        for stat_name in important_stats:
            if stat_name in stats.index:
                value = stats[stat_name]
                if isinstance(value, (int, np.integer)):
                    print(f"  {stat_name:<30} {value:>12}")
                elif isinstance(value, (float, np.floating)):
                    print(f"  {stat_name:<30} {value:>12.2f}")
                else:
                    print(f"  {stat_name:<30} {str(value):>12}")

        # Add ALL VectorBT stats to metrics (store in asset-specific dict)
        asset_lower = asset_name.lower()
        if f'assets_{asset_lower}' not in metrics:
            metrics[f'assets_{asset_lower}'] = {}

        # Convert all stats to dict and clean up keys
        for stat_name, stat_value in stats.items():
            # Convert key: "Win Rate [%]" -> "win_rate_pct"
            clean_key = (stat_name.lower()
                         .replace(' ', '_')
                         .replace('[', '')
                         .replace(']', '')
                         .replace('%', 'pct'))

            # Convert value to JSON-serializable type
            if pd.isna(stat_value):
                continue  # Skip NaN values
            elif isinstance(stat_value, pd.Timedelta):
                # Convert Timedelta to hours (float)
                clean_value = stat_value.total_seconds() / 3600
            elif isinstance(stat_value, (int, np.integer)):
                clean_value = int(stat_value)
            elif isinstance(stat_value, (float, np.floating)):
                clean_value = float(stat_value)
            else:
                # Keep as string for other types
                clean_value = str(stat_value)

            metrics[f'assets_{asset_lower}'][clean_key] = clean_value

        # === DETAILED TRADE ANALYSIS ===
        trades = portfolio.trades
        if trades.count() > 0:
            # Trade duration (в часах)
            # duration уже в барах (1h), так что просто берем напрямую
            durations_bars = trades.duration.values
            durations_hours = durations_bars  # 1 бар = 1 час для freq='1h'
            metrics[f'assets_{asset_lower}']['avg_trade_duration_hours'] = float(np.mean(durations_hours))

            # Win/loss sizes
            returns = trades.returns.values
            winning_trades = returns[returns > 0]
            losing_trades = returns[returns < 0]

            if len(winning_trades) > 0:
                metrics[f'assets_{asset_lower}']['avg_win_size_pct'] = float(np.mean(winning_trades) * 100)
            if len(losing_trades) > 0:
                metrics[f'assets_{asset_lower}']['avg_loss_size_pct'] = float(np.mean(losing_trades) * 100)

            # Consecutive wins/losses
            pnl = trades.pnl.values
            consecutive_wins = 0
            consecutive_losses = 0
            max_consecutive_wins = 0
            max_consecutive_losses = 0

            for p in pnl:
                if p > 0:
                    consecutive_wins += 1
                    consecutive_losses = 0
                    max_consecutive_wins = max(max_consecutive_wins, consecutive_wins)
                elif p < 0:
                    consecutive_losses += 1
                    consecutive_wins = 0
                    max_consecutive_losses = max(max_consecutive_losses, consecutive_losses)

            metrics[f'assets_{asset_lower}']['max_consecutive_wins'] = int(max_consecutive_wins)
            metrics[f'assets_{asset_lower}']['max_consecutive_losses'] = int(max_consecutive_losses)

        # === DRAWDOWN ANALYSIS ===
        drawdowns = portfolio.drawdowns
        if drawdowns.count() > 0:
            # Drawdown durations (в часах)
            dd_durations_bars = drawdowns.duration.values
            dd_durations_hours = dd_durations_bars  # 1 бар = 1 час для freq='1h'

            metrics[f'assets_{asset_lower}']['avg_drawdown_duration_hours'] = float(np.mean(dd_durations_hours))
            metrics[f'assets_{asset_lower}']['max_drawdown_duration_hours'] = float(np.max(dd_durations_hours))

            # Underwater time (% времени в просадке)
            # Считаем как сумму длительностей всех drawdowns / total time
            total_dd_time = np.sum(dd_durations_hours)
            total_time_hours = len(result_df)
            metrics[f'assets_{asset_lower}']['underwater_time_pct'] = float((total_dd_time / total_time_hours) * 100)

        # === POSITION ANALYSIS (для always-in стратегий) ===
        position_target = result_df['position_target']
        total_periods = len(position_target)

        # Long/Short/Neutral time (используем пороги)
        long_mask = position_target > 0.5
        short_mask = position_target < -0.5
        neutral_mask = (position_target >= -0.5) & (position_target <= 0.5)

        metrics[f'assets_{asset_lower}']['long_time_pct'] = float((long_mask.sum() / total_periods) * 100)
        metrics[f'assets_{asset_lower}']['short_time_pct'] = float((short_mask.sum() / total_periods) * 100)
        metrics[f'assets_{asset_lower}']['neutral_time_pct'] = float((neutral_mask.sum() / total_periods) * 100)

        # Leverage statistics
        abs_position = position_target.abs()
        metrics[f'assets_{asset_lower}']['avg_leverage_used'] = float(abs_position.mean())

        # % времени на максимальном leverage (>2.5x)
        max_leverage_mask = abs_position > 2.5
        metrics[f'assets_{asset_lower}']['max_leverage_time_pct'] = float((max_leverage_mask.sum() / total_periods) * 100)

    return metrics, results


def run_evaluation(
    program_path: str,
    output_dir: str = None,
    save_results: bool = True,
) -> Dict[str, Any]:
    """
    Run portfolio evaluation on full 3-month period.

    Args:
        program_path: Path to strategy program
        output_dir: Directory to save results
        save_results: Whether to save parquet/csv files

    Returns:
        Metrics dict with Sharpe ratio and APR
    """
    print(f"{'='*80}")
    print("MULTI-ASSET PORTFOLIO EVALUATION")
    print(f"{'='*80}")
    print(f"Strategy: {program_path}")
    print(f"Assets: BTC (40%), ETH (40%), SOL (20%)")
    print(f"Period: Full 3-month (contains bull + crash market states)")
    print(f"Fitness: Calmar Ratio (APR / MaxDD) | Target: 100-1000% APR")
    print(f"{'='*80}\n")

    # Create output directory
    if output_dir is None:
        output_dir = str(Path(program_path).parent / "results_portfolio")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load full 3-month data (naturally contains diverse market conditions)
    print("Loading market data for all assets...")

    full_data = fetch_multi_asset_futures_data(
        symbols=["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
        timeframe="1h",
        period="3mo",
        force_refresh=False,
        include_funding=True
    )

    print(f"Loaded {len(list(full_data.values())[0])} candles per asset")

    # Run evaluation on full period
    metrics, results = evaluate_portfolio_period(
        program_path, full_data, "FULL"
    )

    print(f"\n{'='*80}")
    print("PORTFOLIO METRICS")
    print(f"{'='*80}")

    # Show key metrics first
    sharpe = metrics.get('portfolio_sharpe', 0)
    apr = metrics.get('portfolio_annual_return_pct', 0)
    max_dd = metrics.get('portfolio_max_dd_pct', 0)

    # Helper function for Calmar calculation (shared with fitness)
    def calc_hybrid_calmar(apr_val: float, dd_val: float, dd_tgt: float = 15.0, strength: float = 0.05) -> float:
        """Hybrid² Calmar: log smoothing + minimum threshold + exp penalty."""
        if apr_val <= 0:
            return -100.0
        abs_dd = abs(dd_val)
        smooth_dd = abs_dd + 2.0 * np.log1p(abs_dd / 100.0)
        smooth_dd = max(smooth_dd, 2.0)  # Minimum 2% DD threshold
        base_calmar = apr_val / smooth_dd
        excess_dd = max(0, abs_dd - dd_tgt)
        exp_penalty = np.exp(-strength * excess_dd)
        return base_calmar * exp_penalty

    calmar_display = calc_hybrid_calmar(apr, max_dd, dd_tgt=15.0, strength=0.05)

    print(f"\n📊 PRIMARY METRICS:")
    print(f"  🏆 Calmar Ratio (fitness): {calmar_display:.3f} (hybrid: log-smoothed + exp-penalty)")
    print(f"  💰 Annual Return (APR): {apr:.1f}%")
    print(f"  📉 Max Drawdown: {max_dd:.1f}%")
    print(f"  📊 Sharpe Ratio: {sharpe:.3f}")

    print(f"\n🎯 PER-ASSET METRICS (Sharpe | Calmar | Omega):")
    print(f"  BTC: {metrics.get('assets_btc_sharpe', metrics.get('assets_btc', {}).get('sharpe', 0)):.3f} | {metrics.get('assets_btc', {}).get('calmar_ratio', 0):.2f} | {metrics.get('assets_btc', {}).get('omega_ratio', 0):.3f}  |  Trades: {metrics.get('assets_btc', {}).get('total_trades', 0):.0f}  |  Win: {metrics.get('assets_btc', {}).get('win_rate_pct', 0):.1f}%")
    print(f"  ETH: {metrics.get('assets_eth_sharpe', metrics.get('assets_eth', {}).get('sharpe', 0)):.3f} | {metrics.get('assets_eth', {}).get('calmar_ratio', 0):.2f} | {metrics.get('assets_eth', {}).get('omega_ratio', 0):.3f}  |  Trades: {metrics.get('assets_eth', {}).get('total_trades', 0):.0f}  |  Win: {metrics.get('assets_eth', {}).get('win_rate_pct', 0):.1f}%")
    print(f"  SOL: {metrics.get('assets_sol_sharpe', metrics.get('assets_sol', {}).get('sharpe', 0)):.3f} | {metrics.get('assets_sol', {}).get('calmar_ratio', 0):.2f} | {metrics.get('assets_sol', {}).get('omega_ratio', 0):.3f}  |  Trades: {metrics.get('assets_sol', {}).get('total_trades', 0):.0f}  |  Win: {metrics.get('assets_sol', {}).get('win_rate_pct', 0):.1f}%")

    print(f"\n💰 PORTFOLIO SUMMARY:")
    print(f"  Total Return: {metrics.get('portfolio_total_return_pct', 0):.1f}%  |  Win Rate: {metrics.get('portfolio_win_rate_pct', 0):.1f}%")
    print(f"  Diversification: {metrics.get('diversification_correlation_benefit_pct', 0):.1f}% vol reduction  |  Avg Correlation: {metrics.get('diversification_avg_correlation', 0):.2f}")

    # Top metrics breakdown
    print(f"\n📊 TOP PERFORMANCE BREAKDOWN")
    print(f"{'='*80}")

    # Per-asset analysis
    asset_data = []
    for asset in ['BTC', 'ETH', 'SOL']:
        asset_lower = asset.lower()
        asset_sharpe = metrics.get(f'assets_{asset_lower}_sharpe', metrics.get(f'assets_{asset_lower}', {}).get('sharpe', 0))
        asset_market = metrics.get(f'assets_{asset_lower}', {}).get('market_return_pct', 0)
        weight = {'BTC': 0.40, 'ETH': 0.40, 'SOL': 0.20}[asset]
        asset_data.append({
            'asset': asset,
            'sharpe': asset_sharpe,
            'market': asset_market,
            'weight': weight,
            'contribution': asset_sharpe * weight  # Approximate contribution to portfolio
        })

    asset_df = pd.DataFrame(asset_data).sort_values('sharpe', ascending=False)

    print(f"\n  Asset Performance (sorted by Sharpe):")
    print(f"  {'-'*80}")
    print(f"  {'Asset':<8} {'Sharpe':<10} {'Market':<12} {'Weight':<10} {'Contribution':<15}")
    print(f"  {'-'*80}")
    for _, row in asset_df.iterrows():
        print(f"  {row['asset']:<8} {row['sharpe']:>9.3f}  {row['market']:>10.1f}%  {row['weight']*100:>8.0f}%  {row['contribution']:>14.3f}")

    # Key insights
    best_asset = asset_df.iloc[0]['asset']
    worst_asset = asset_df.iloc[-1]['asset']

    print(f"\n  💡 Key Insights:")
    print(f"  • Best performer: {best_asset} (Sharpe {asset_df.iloc[0]['sharpe']:.3f})")
    print(f"  • Weakest link: {worst_asset} (Sharpe {asset_df.iloc[-1]['sharpe']:.3f})")
    print(f"  • Portfolio benefit: {metrics.get('diversification_correlation_benefit_pct', 0):.1f}% vol reduction from diversification")
    print(f"  • Avg correlation: {metrics.get('diversification_avg_correlation', 0):.3f} (lower = better diversification)")

    # Calculate Robust Calmar Ratio with hybrid approach + fee penalty
    def calculate_robust_calmar_hybrid(
        apr: float,
        max_dd: float,
        total_fees_paid: float = 0.0,
        init_cash: float = 10000.0,
        dd_target: float = 15.0,
        penalty_strength: float = 0.05,
        fee_target: float = 0.03
    ) -> float:
        """
        Hybrid² Calmar: Log smoothing + Min threshold + Exp penalty + Fee penalty.

        Quadruple protection against edge cases:
        1. Log smoothing: Softens very small DD (continuous gradients)
        2. Min threshold: Caps DD at 2% minimum (prevents overfitting)
        3. Exp penalty: Smoothly punishes DD > target (no hard jumps)
        4. Fee penalty: Punishes excessive trading costs (> 3% of capital)

        Args:
            apr: Annual percentage return
            max_dd: Maximum drawdown (negative)
            total_fees_paid: Total fees in dollars (default: 0)
            init_cash: Initial capital (default: 10000)
            dd_target: Target DD level (default: 15%)
            penalty_strength: Exponential penalty rate (default: 0.05)
            fee_target: Target fee burden as % of capital (default: 0.03 = 3%)

        Returns:
            Robust Calmar ratio with continuous penalties

        Examples:
            APR 100%, DD 10%, fees 2% → Calmar ~8.5 (excellent)
            APR 100%, DD 0.1%, fees 1% → Calmar ~50 (capped at 2% min DD)
            APR 100%, DD 25%, fees 5% → Calmar ~1.2 (DD + fee penalties)
            APR 100%, DD 10%, fees 10% → Calmar ~2.8 (heavy fee penalty)
            APR ≤ 0 → -100 (rejected immediately)
        """
        if apr <= 0:
            return -100.0

        abs_dd = abs(max_dd)

        # Step 1: Log smoothing for small DD (prevents division by near-zero)
        # smooth_dd = abs_dd + k * log(1 + abs_dd/100)
        k_smooth = 2.0
        smooth_dd = abs_dd + k_smooth * np.log1p(abs_dd / 100.0)

        # Step 1.5: Apply minimum threshold (prevent extreme overfitting)
        # Even with log smoothing, DD < 2% is unrealistic for 3x leverage crypto
        smooth_dd = max(smooth_dd, 2.0)

        # Step 2: Base Calmar (now safe from division issues)
        base_calmar = apr / smooth_dd

        # Step 3: Exponential penalty for DD > target
        # penalty = exp(-strength * excess_dd)
        excess_dd = max(0, abs_dd - dd_target)
        dd_penalty = np.exp(-penalty_strength * excess_dd)

        # Step 4: Fee penalty (quadratic - fees hurt more than DD!)
        # fee_burden = total_fees / capital (e.g. 0.06 = 6%)
        fee_burden = total_fees_paid / init_cash if init_cash > 0 else 0

        # Penalty grows quadratically for fees > target
        # 3% fees → penalty 1.0 (no change)
        # 6% fees → penalty 2.0 (halve fitness!)
        # 12% fees → penalty 4.0 (quarter fitness!)
        if fee_burden > fee_target:
            fee_penalty = (fee_burden / fee_target) ** 1.5  # Superlinear penalty
        else:
            fee_penalty = 1.0  # No penalty if within target

        # Final Calmar with smooth penalties
        return (base_calmar * dd_penalty) / fee_penalty

    # Collect total fees from all assets
    total_fees_btc = metrics.get('assets_btc', {}).get('total_fees_paid', 0)
    total_fees_eth = metrics.get('assets_eth', {}).get('total_fees_paid', 0)
    total_fees_sol = metrics.get('assets_sol', {}).get('total_fees_paid', 0)
    total_fees_portfolio = total_fees_btc + total_fees_eth + total_fees_sol

    # Use balanced settings for 3x leverage crypto + fee penalty
    calmar = calculate_robust_calmar_hybrid(
        apr, max_dd,
        total_fees_paid=total_fees_portfolio,
        init_cash=10000.0,    # Portfolio starting capital
        dd_target=15.0,       # Target 15% DD (reasonable for 3x)
        penalty_strength=0.05, # Moderate penalty for excess risk
        fee_target=0.03       # Target 3% fee burden
    )

    # Calculate components for display
    abs_dd = abs(max_dd)
    smooth_dd = abs_dd + 2.0 * np.log1p(abs_dd / 100.0)
    smooth_dd = max(smooth_dd, 2.0)  # Apply minimum threshold
    base_calmar = apr / smooth_dd if apr > 0 else 0
    excess_dd = max(0, abs_dd - 15.0)
    dd_penalty = np.exp(-0.05 * excess_dd)

    # Fee penalty calculation
    fee_burden = total_fees_portfolio / 10000.0  # Percentage of capital
    fee_target = 0.03  # 3%
    if fee_burden > fee_target:
        fee_penalty = (fee_burden / fee_target) ** 1.5
    else:
        fee_penalty = 1.0

    print(f"\n{'='*80}")
    print(f"🏆 FITNESS SCORE (Hybrid² Calmar: log + min + DD penalty + FEE penalty)")
    print(f"{'='*80}")
    print(f"  🎯 Final Calmar (fitness): {calmar:.3f}")
    print(f"     • Base Calmar: {base_calmar:.3f} (APR {apr:.1f}% / smooth_dd {smooth_dd:.1f}%)")
    print(f"     • DD Penalty: {dd_penalty:.3f} (excess DD: {excess_dd:.1f}% over 15% target)")
    print(f"     • Fee Penalty: {fee_penalty:.3f} (fees: ${total_fees_portfolio:.0f} = {fee_burden*100:.1f}% of capital)")
    print(f"  📊 Sharpe Ratio: {sharpe:.3f}")
    print(f"  💰 Annual Return: {apr:.1f}%")
    print(f"  📉 Max Drawdown: {abs_dd:.1f}%")
    print(f"  💸 Total Fees: ${total_fees_portfolio:.0f} ({fee_burden*100:.1f}% of capital)")
    if excess_dd > 0:
        print(f"  ⚠️  Risk Warning: DD {excess_dd:.1f}% above target (15%), penalty applied")
    if fee_burden > fee_target:
        print(f"  🚨 FEE WARNING: {fee_burden*100:.1f}% > {fee_target*100:.0f}% target! Penalty {fee_penalty:.2f}x applied")
    btc_market = metrics.get('assets_btc', {}).get('market_return_pct', 0)
    if apr > btc_market:
        print(f"  ✅ Strategy BEATS market (BTC: {btc_market:.1f}%)")
    else:
        print(f"  ❌ Strategy LOSES to market (BTC: {btc_market:.1f}%)")
    print(f"{'='*80}\n")

    # Save results
    if save_results:
        for asset, df in results.items():
            df.to_parquet(output_path / f"result_{asset.lower()}.parquet")

        # Save trades to CSV for detailed analysis
        print(f"\n💾 Saving trades to CSV...")
        for asset, df in results.items():
            asset_lower = asset.lower()

            # Recreate portfolio to extract trades
            position_target = df['position_target']
            orders = position_target / 3.0  # Convert to percentage

            # Get capital allocation
            capital_allocation = {'BTC': 0.40, 'ETH': 0.40, 'SOL': 0.20}
            weight = capital_allocation.get(asset, 0.20)
            init_cash = 10000.0 * weight

            # Realistic trading costs (60% limit, 40% market)
            weighted_fee = 0.00032  # 0.032% (maker 0.02% + taker 0.05%)

            slippage_map = {
                'BTC': 0.00015,  # 0.015%
                'ETH': 0.00026,  # 0.026%
                'SOL': 0.00044,  # 0.044%
            }
            asset_slippage = slippage_map.get(asset, 0.0003)

            # Create portfolio
            portfolio = vbt.Portfolio.from_orders(
                close=df['close'],
                size=orders,
                size_type='targetpercent',
                fees=weighted_fee,
                slippage=asset_slippage,
                init_cash=init_cash,
                freq='1h',
                direction='both'
            )

            # Extract trades
            trades = portfolio.trades.records_readable

            if len(trades) > 0:
                # Save to CSV
                trades_file = output_path / f"trades_{asset_lower}.csv"
                trades.to_csv(trades_file, index=False)
                print(f"  ✓ Saved {len(trades)} trades for {asset} → {trades_file.name}")
            else:
                print(f"  ⚠️  No trades found for {asset}")

        # Restructure metrics with grouped keys for better organization
        # Keep combined_score at root level (required by Shinka)
        metrics_with_score = {
            # Root level - Shinka compatibility
            'combined_score': calmar,  # Calmar Ratio: APR / MaxDD (Shinka reads this)
            'calmar': calmar,  # Calmar Ratio (fitness metric)
            'sharpe': sharpe,  # Sharpe Ratio
            'apr': apr,  # Annual % Return (short alias)
            'max_drawdown_pct': max_dd,  # Important risk metric

            # Public interface - key metrics for quick overview
            'public': {
                'calmar': calmar,  # Fitness metric
                'sharpe': sharpe,
                'apr': apr,
                'max_drawdown_pct': max_dd,
                'total_return_pct': metrics.get('portfolio_total_return_pct', 0),
                'btc_sharpe': metrics.get('assets_btc_sharpe', 0),
                'eth_sharpe': metrics.get('assets_eth_sharpe', 0),
                'sol_sharpe': metrics.get('assets_sol_sharpe', 0),
                'btc_calmar': metrics.get('assets_btc', {}).get('calmar_ratio', 0),
                'eth_calmar': metrics.get('assets_eth', {}).get('calmar_ratio', 0),
                'sol_calmar': metrics.get('assets_sol', {}).get('calmar_ratio', 0),
                'btc_omega': metrics.get('assets_btc', {}).get('omega_ratio', 0),
                'eth_omega': metrics.get('assets_eth', {}).get('omega_ratio', 0),
                'sol_omega': metrics.get('assets_sol', {}).get('omega_ratio', 0),
            },

            # Portfolio-level metrics (grouped)
            'portfolio': {
                'calmar': calmar,  # Fitness metric (with fee penalty)
                'sharpe': metrics.get('portfolio_sharpe', 0),
                'max_dd_pct': metrics.get('portfolio_max_dd_pct', 0),
                'total_return_pct': metrics.get('portfolio_total_return_pct', 0),
                'annual_return_pct': metrics.get('portfolio_annual_return_pct', 0),
                'win_rate_pct': metrics.get('portfolio_win_rate_pct', 0),
                'volatility_pct': metrics.get('portfolio_volatility_pct', 0),
                'total_fees_paid': total_fees_portfolio,
                'fee_burden_pct': fee_burden * 100,  # % of capital
                'fee_penalty': fee_penalty,  # Penalty multiplier applied
            },

            # Per-asset metrics (grouped)
            'assets': {
                'btc': {
                    'sharpe': metrics.get('assets_btc_sharpe', 0),
                    **metrics.get('assets_btc', {})
                },
                'eth': {
                    'sharpe': metrics.get('assets_eth_sharpe', 0),
                    **metrics.get('assets_eth', {})
                },
                'sol': {
                    'sharpe': metrics.get('assets_sol_sharpe', 0),
                    **metrics.get('assets_sol', {})
                },
            },

            # Diversification metrics (grouped)
            'diversification': {
                'avg_correlation': metrics.get('diversification_avg_correlation', 0),
                'correlation_benefit_pct': metrics.get('diversification_correlation_benefit_pct', 0),
            },

            # Meta info
            'period': metrics.get('period', 'UNKNOWN'),
            'num_candles': metrics.get('num_candles', 0),
        }

        with open(output_path / "metrics.json", 'w') as f:
            json.dump(metrics_with_score, f, indent=2)

        # Create correct.json for Shinka compatibility (simple format)
        correct_data = {
            'correct': True,  # Always True if evaluation completed without errors
            'error': None
        }

        with open(output_path / "correct.json", 'w') as f:
            json.dump(correct_data, f, indent=2)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multi-asset portfolio strategy")
    parser.add_argument(
        "--program_path",
        type=str,
        default="initial_portfolio.py",
        help="Path to portfolio strategy program"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Directory to save results (Shinka compatibility)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Legacy alias for results_dir"
    )

    args = parser.parse_args()

    # Use results_dir if provided, otherwise fall back to output_dir
    output_dir = args.results_dir or args.output_dir

    # Run evaluation
    metrics = run_evaluation(
        program_path=args.program_path,
        output_dir=output_dir,
        save_results=True
    )
