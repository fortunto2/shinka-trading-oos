"""
Data loader for crypto futures using ccxt (Binance).

Features:
    - OHLCV data for BTC/USDT perpetual futures
    - Funding rates (perpetual futures specific)
    - Open Interest (optional)
    - Caching for faster re-runs
"""

import ccxt
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import time


# Cache directory
CACHE_DIR = Path(__file__).parent / "datasets"
CACHE_DIR.mkdir(exist_ok=True)


def fetch_futures_ohlcv(
    symbol: str = "BTC/USDT:USDT",
    timeframe: str = "1h",
    since: str = None,
    limit: int = 1000,
    force_refresh: bool = False,
    exchange_name: str = "okx",
) -> pd.DataFrame:
    """
    Fetch OHLCV data for futures from OKX (or other exchanges).

    Args:
        symbol: Trading pair (e.g., 'BTC/USDT:USDT' for perpetual)
        timeframe: Candle timeframe ('1h', '4h', '1d', etc.)
        since: Start date (YYYY-MM-DD or datetime)
        limit: Max candles to fetch (default 1000, max 1500 per request)
        force_refresh: If True, bypass cache
        exchange_name: Exchange to use ('okx', 'bybit', etc.)

    Returns:
        DataFrame with columns: datetime, open, high, low, close, volume
    """
    # Create cache filename
    symbol_safe = symbol.replace("/", "-").replace(":", "_")
    if since:
        since_str = since if isinstance(since, str) else since.strftime("%Y%m%d")
        cache_file = CACHE_DIR / f"{exchange_name}_{symbol_safe}_{timeframe}_{since_str}_{limit}.parquet"
    else:
        cache_file = CACHE_DIR / f"{exchange_name}_{symbol_safe}_{timeframe}_latest_{limit}.parquet"

    # Try to load from cache
    if not force_refresh and cache_file.exists():
        print(f"Loading cached data from {cache_file}")
        df = pd.read_parquet(cache_file)
        df['datetime'] = pd.to_datetime(df['datetime'], utc=True)
        return df

    print(f"Fetching {symbol} futures data from {exchange_name.upper()}...")

    # Initialize exchange
    exchange_class = getattr(ccxt, exchange_name)
    exchange = exchange_class({
        'enableRateLimit': True,
        'options': {
            'defaultType': 'swap',  # Use perpetual swaps (futures)
        }
    })

    # Parse since parameter
    if since:
        if isinstance(since, str):
            since_dt = pd.to_datetime(since, utc=True)
        else:
            since_dt = since
        since_ms = int(since_dt.timestamp() * 1000)
    else:
        # Default: last 1000 candles
        since_ms = None

    # Fetch OHLCV data
    all_candles = []
    current_since = since_ms

    print(f"  Timeframe: {timeframe}")
    print(f"  Start: {since if since else 'Latest candles'}")
    print(f"  Limit: {limit}")

    while True:
        try:
            # Fetch batch
            ohlcv = exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=current_since,
                limit=min(300, limit - len(all_candles))  # OKX max 300 per request
            )

            if not ohlcv:
                break

            all_candles.extend(ohlcv)
            print(f"  Fetched {len(ohlcv)} candles (total: {len(all_candles)})")

            # Check if we got enough or reached the end
            if len(all_candles) >= limit or len(ohlcv) < 100:
                break

            # Update since to last candle timestamp + 1ms
            current_since = ohlcv[-1][0] + 1

            # Rate limiting
            time.sleep(exchange.rateLimit / 1000)

        except Exception as e:
            print(f"Error fetching data: {e}")
            if len(all_candles) > 0:
                print("Using partial data...")
                break
            else:
                raise

    # Convert to DataFrame
    df = pd.DataFrame(
        all_candles,
        columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
    )

    # Convert timestamp to datetime
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df = df.drop('timestamp', axis=1)

    # Reorder columns
    df = df[['datetime', 'open', 'high', 'low', 'close', 'volume']]

    # Sort by datetime
    df = df.sort_values('datetime').reset_index(drop=True)

    # Remove duplicates
    df = df.drop_duplicates(subset='datetime', keep='last')

    print(f"Downloaded {len(df)} candles from {df['datetime'].iloc[0]} to {df['datetime'].iloc[-1]}")

    # Save to cache
    df.to_parquet(cache_file)
    print(f"Saved to cache: {cache_file}")

    return df


def fetch_funding_rates(
    symbol: str = "BTC/USDT:USDT",
    since: str = None,
    limit: int = 1000,
    force_refresh: bool = False,
    exchange_name: str = "okx",
) -> pd.DataFrame:
    """
    Fetch funding rate history for perpetual futures.

    Funding rates:
        - Positive: Longs pay shorts (bullish sentiment)
        - Negative: Shorts pay longs (bearish sentiment)
        - Updated every 8 hours typically

    Args:
        symbol: Trading pair (perpetual futures only)
        since: Start date (YYYY-MM-DD)
        limit: Max records to fetch
        force_refresh: Bypass cache
        exchange_name: Exchange to use ('okx', 'bybit', etc.)

    Returns:
        DataFrame with columns: datetime, funding_rate
    """
    # Create cache filename
    symbol_safe = symbol.replace("/", "-").replace(":", "_")
    if since:
        since_str = since if isinstance(since, str) else since.strftime("%Y%m%d")
        cache_file = CACHE_DIR / f"{exchange_name}_{symbol_safe}_funding_{since_str}_{limit}.parquet"
    else:
        cache_file = CACHE_DIR / f"{exchange_name}_{symbol_safe}_funding_latest_{limit}.parquet"

    # Try cache
    if not force_refresh and cache_file.exists():
        print(f"Loading cached funding rates from {cache_file}")
        df = pd.read_parquet(cache_file)
        df['datetime'] = pd.to_datetime(df['datetime'], utc=True)
        return df

    print(f"Fetching funding rates for {symbol} from {exchange_name.upper()}...")

    # Initialize exchange
    exchange_class = getattr(ccxt, exchange_name)
    exchange = exchange_class({
        'enableRateLimit': True,
        'options': {'defaultType': 'swap'}
    })

    # Parse since
    if since:
        since_dt = pd.to_datetime(since, utc=True)
        since_ms = int(since_dt.timestamp() * 1000)
    else:
        since_ms = None

    # Fetch funding rate history
    try:
        funding_history = exchange.fetch_funding_rate_history(
            symbol=symbol,
            since=since_ms,
            limit=limit
        )

        if not funding_history:
            print("No funding rate data available")
            return pd.DataFrame(columns=['datetime', 'funding_rate'])

        # Convert to DataFrame
        df = pd.DataFrame([
            {
                'datetime': pd.to_datetime(item['timestamp'], unit='ms', utc=True),
                'funding_rate': item['fundingRate']
            }
            for item in funding_history
        ])

        df = df.sort_values('datetime').reset_index(drop=True)

        print(f"Fetched {len(df)} funding rate records")
        print(f"  Date range: {df['datetime'].iloc[0]} to {df['datetime'].iloc[-1]}")
        print(f"  Avg rate: {df['funding_rate'].mean():.6f}")

        # Save to cache
        df.to_parquet(cache_file)
        print(f"Saved to cache: {cache_file}")

        return df

    except Exception as e:
        print(f"Error fetching funding rates: {e}")
        return pd.DataFrame(columns=['datetime', 'funding_rate'])


def merge_ohlcv_with_funding(
    ohlcv_df: pd.DataFrame,
    funding_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge OHLCV data with funding rates.

    Funding rates are updated every 8h, so we'll forward-fill to match hourly data.

    Args:
        ohlcv_df: OHLCV DataFrame with 'datetime' column
        funding_df: Funding rate DataFrame with 'datetime' and 'funding_rate'

    Returns:
        Merged DataFrame with funding_rate column added
    """
    if funding_df.empty:
        ohlcv_df['funding_rate'] = 0.0
        return ohlcv_df

    # Merge on datetime with forward fill
    merged = pd.merge_asof(
        ohlcv_df.sort_values('datetime'),
        funding_df[['datetime', 'funding_rate']].sort_values('datetime'),
        on='datetime',
        direction='backward'  # Use last known funding rate
    )

    # Fill any remaining NaNs with 0
    merged['funding_rate'] = merged['funding_rate'].fillna(0)

    return merged


def fetch_crypto_futures_data(
    symbol: str = "BTC/USDT:USDT",
    timeframe: str = "1h",
    period: str = "2y",
    force_refresh: bool = False,
    include_funding: bool = True,
) -> pd.DataFrame:
    """
    Main function to fetch complete futures data with funding rates.

    Args:
        symbol: Trading pair (perpetual futures)
        timeframe: Candle timeframe
        period: Time period ('1mo', '3mo', '6mo', '1y', '2y', etc.)
        force_refresh: Bypass cache
        include_funding: Include funding rate data

    Returns:
        DataFrame with OHLCV + funding_rate columns
    """
    # Parse period to get since date
    period_map = {
        '1mo': 30,
        '3mo': 90,
        '6mo': 180,
        '1y': 365,
        '2y': 730,
        '3y': 1095,
    }

    days = period_map.get(period, 730)
    since = datetime.now() - timedelta(days=days)
    since_str = since.strftime("%Y-%m-%d")

    # Calculate number of candles needed
    timeframe_hours = {
        '1m': 1/60, '5m': 5/60, '15m': 15/60, '30m': 30/60,
        '1h': 1, '2h': 2, '4h': 4, '6h': 6, '12h': 12,
        '1d': 24, '1w': 168
    }
    hours_per_candle = timeframe_hours.get(timeframe, 1)
    limit = int((days * 24) / hours_per_candle) + 100  # +100 buffer

    # Fetch OHLCV
    ohlcv_df = fetch_futures_ohlcv(
        symbol=symbol,
        timeframe=timeframe,
        since=since_str,
        limit=limit,
        force_refresh=force_refresh
    )

    # Fetch and merge funding rates
    if include_funding:
        funding_df = fetch_funding_rates(
            symbol=symbol,
            since=since_str,
            limit=limit // 8 + 100,  # Funding every 8h
            force_refresh=force_refresh
        )

        ohlcv_df = merge_ohlcv_with_funding(ohlcv_df, funding_df)
    else:
        ohlcv_df['funding_rate'] = 0.0

    return ohlcv_df


# Backward compatibility with old data_loader interface
def fetch_crypto_data(
    symbol: str = "BTC-USD",
    period: str = "2y",
    interval: str = "1h",
    force_refresh: bool = False
) -> pd.DataFrame:
    """
    Compatibility wrapper for old data_loader.py interface.

    Maps spot symbols to futures and uses new loader.
    """
    # Map spot symbols to futures
    symbol_map = {
        "BTC-USD": "BTC/USDT:USDT",
        "BTC/USD": "BTC/USDT:USDT",
        "ETH-USD": "ETH/USDT:USDT",
        "ETH/USD": "ETH/USDT:USDT",
    }

    futures_symbol = symbol_map.get(symbol, "BTC/USDT:USDT")

    return fetch_crypto_futures_data(
        symbol=futures_symbol,
        timeframe=interval,
        period=period,
        force_refresh=force_refresh,
        include_funding=True
    )


def align_multi_asset_timestamps(
    data: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """
    Align timestamps across multiple assets to ensure they all have the same datetime index.

    Uses inner join to keep only common timestamps across all assets.
    This is critical for correlation analysis and portfolio-level calculations.

    Args:
        data: Dict of {asset_name: DataFrame} where each DataFrame has 'datetime' column

    Returns:
        Dict with same structure but all DataFrames aligned to common timestamps

    Example:
        >>> data = {
        ...     'BTC': df_btc,  # 1000 rows
        ...     'ETH': df_eth,  # 998 rows (2 missing)
        ...     'SOL': df_sol   # 995 rows (5 missing)
        ... }
        >>> aligned = align_multi_asset_timestamps(data)
        >>> # All DataFrames now have 995 rows with identical timestamps
    """
    if not data:
        return {}

    # Get intersection of all timestamps
    common_timestamps = None

    for asset, df in data.items():
        if common_timestamps is None:
            common_timestamps = set(df['datetime'])
        else:
            common_timestamps = common_timestamps.intersection(set(df['datetime']))

    if not common_timestamps:
        raise ValueError("No common timestamps found across all assets!")

    common_timestamps = sorted(common_timestamps)

    # Filter each asset to common timestamps
    aligned = {}
    for asset, df in data.items():
        aligned_df = df[df['datetime'].isin(common_timestamps)].copy()
        aligned_df = aligned_df.sort_values('datetime').reset_index(drop=True)
        aligned[asset] = aligned_df

    # Verify alignment
    first_asset = list(aligned.keys())[0]
    ref_length = len(aligned[first_asset])

    for asset, df in aligned.items():
        if len(df) != ref_length:
            raise ValueError(f"Alignment failed: {asset} has {len(df)} rows, expected {ref_length}")

    print(f"\n{'='*80}")
    print("TIMESTAMP ALIGNMENT")
    print(f"{'='*80}")
    print(f"Common timestamps: {len(common_timestamps)}")
    for asset, df in data.items():
        original_len = len(df)
        aligned_len = len(aligned[asset])
        dropped = original_len - aligned_len
        print(f"  {asset}: {original_len} → {aligned_len} ({dropped} dropped)")

    return aligned


def fetch_multi_asset_futures_data(
    symbols: list[str] = None,
    timeframe: str = "1h",
    period: str = "3mo",
    force_refresh: bool = False,
    include_funding: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Fetch OHLCV + funding data for multiple assets with timestamp alignment.

    Args:
        symbols: List of futures symbols (default: BTC, ETH, SOL)
        timeframe: Candle timeframe ('1h', '4h', etc.)
        period: Time period ('1mo', '3mo', '6mo', '1y', '2y')
        force_refresh: Bypass cache
        include_funding: Include funding rate data

    Returns:
        Dict of {asset_name: DataFrame} with aligned timestamps

    Example:
        >>> data = fetch_multi_asset_futures_data(
        ...     symbols=["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
        ...     timeframe="1h",
        ...     period="3mo"
        ... )
        >>> # Returns: {'BTC': df_btc, 'ETH': df_eth, 'SOL': df_sol}
        >>> # All DataFrames have identical timestamps for correlation analysis
    """
    if symbols is None:
        symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]

    print(f"\n{'='*80}")
    print(f"FETCHING MULTI-ASSET FUTURES DATA")
    print(f"{'='*80}")
    print(f"Assets: {', '.join([s.split('/')[0] for s in symbols])}")
    print(f"Timeframe: {timeframe}")
    print(f"Period: {period}")
    print(f"{'='*80}\n")

    data = {}

    # Fetch data for each asset
    for symbol in symbols:
        asset_name = symbol.split('/')[0]  # Extract BTC from BTC/USDT:USDT

        print(f"\nFetching {asset_name}...")
        df = fetch_crypto_futures_data(
            symbol=symbol,
            timeframe=timeframe,
            period=period,
            force_refresh=force_refresh,
            include_funding=include_funding
        )

        data[asset_name] = df
        print(f"  {asset_name}: {len(df)} candles loaded")

    # Align timestamps across all assets
    print(f"\nAligning timestamps across all assets...")
    aligned_data = align_multi_asset_timestamps(data)

    return aligned_data


if __name__ == "__main__":
    # Test the loader
    print("="*80)
    print("TESTING FUTURES DATA LOADER")
    print("="*80)

    # Test OHLCV
    df = fetch_crypto_futures_data(
        symbol="BTC/USDT:USDT",
        timeframe="1h",
        period="1mo",
        force_refresh=False,
        include_funding=True
    )

    print("\n" + "="*80)
    print("SAMPLE DATA")
    print("="*80)
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nDate range: {df['datetime'].min()} to {df['datetime'].max()}")

    print("\n" + "="*80)
    print("FUNDING RATE STATS")
    print("="*80)
    print(f"Mean: {df['funding_rate'].mean():.6f}")
    print(f"Std:  {df['funding_rate'].std():.6f}")
    print(f"Min:  {df['funding_rate'].min():.6f}")
    print(f"Max:  {df['funding_rate'].max():.6f}")

    # Analyze funding rate sentiment
    positive_funding = (df['funding_rate'] > 0).sum()
    negative_funding = (df['funding_rate'] < 0).sum()
    print(f"\nPositive funding (longs pay shorts): {positive_funding} ({positive_funding/len(df)*100:.1f}%)")
    print(f"Negative funding (shorts pay longs): {negative_funding} ({negative_funding/len(df)*100:.1f}%)")

    # Test multi-asset loader
    print("\n" + "="*80)
    print("TESTING MULTI-ASSET LOADER")
    print("="*80)

    multi_data = fetch_multi_asset_futures_data(
        symbols=["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
        timeframe="1h",
        period="1mo",
        force_refresh=False,
        include_funding=True
    )

    print("\n" + "="*80)
    print("MULTI-ASSET DATA SUMMARY")
    print("="*80)

    for asset, df_asset in multi_data.items():
        print(f"\n{asset}:")
        print(f"  Shape: {df_asset.shape}")
        print(f"  Date range: {df_asset['datetime'].min()} to {df_asset['datetime'].max()}")
        print(f"  Avg funding rate: {df_asset['funding_rate'].mean():.6f}")

    # Verify timestamp alignment
    print("\n" + "="*80)
    print("TIMESTAMP ALIGNMENT VERIFICATION")
    print("="*80)

    btc_times = multi_data['BTC']['datetime'].values
    eth_times = multi_data['ETH']['datetime'].values
    sol_times = multi_data['SOL']['datetime'].values

    all_aligned = (
        len(btc_times) == len(eth_times) == len(sol_times) and
        all(btc_times == eth_times) and
        all(btc_times == sol_times)
    )

    if all_aligned:
        print("✅ All timestamps perfectly aligned!")
        print(f"   Common length: {len(btc_times)} candles")
    else:
        print("❌ Timestamp alignment failed!")

    # Calculate correlation
    print("\n" + "="*80)
    print("PRICE CORRELATION ANALYSIS")
    print("="*80)

    btc_returns = multi_data['BTC']['close'].pct_change()
    eth_returns = multi_data['ETH']['close'].pct_change()
    sol_returns = multi_data['SOL']['close'].pct_change()

    corr_btc_eth = btc_returns.corr(eth_returns)
    corr_btc_sol = btc_returns.corr(sol_returns)
    corr_eth_sol = eth_returns.corr(sol_returns)

    print(f"BTC-ETH correlation: {corr_btc_eth:.3f}")
    print(f"BTC-SOL correlation: {corr_btc_sol:.3f}")
    print(f"ETH-SOL correlation: {corr_eth_sol:.3f}")
    print(f"Average correlation: {(corr_btc_eth + corr_btc_sol + corr_eth_sol) / 3:.3f}")

    print("\n" + "="*80)
    print("✅ Multi-asset data loader test complete!")
    print("="*80)
