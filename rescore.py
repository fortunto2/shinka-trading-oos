"""Re-score saved Shinka generations on an arbitrary 3-month window.

Usage: rescore.py <run_dir> <end_iso> <out_json> [gen ...]
Env: FUNDING=okx|binance|none (okx needs fetch_okx_funding.py first), EVAL_DIR=<evaluator dir>.
The evaluator's data loader takes "3 months back from now"; we freeze `now`
at <end_iso> so the same code fetches the window ending there.
"""
import json
import sys
import types
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# evaluator/current = run 1 version; evaluator/547b7f8 = run 2 version (set EVAL_DIR)
EX = Path(__import__("os").environ.get("EVAL_DIR", str(ROOT / "evaluator" / "current")))

# evaluate_portfolio imports shinka only for its CLI wrapper
shinka = types.ModuleType("shinka")
core = types.ModuleType("shinka.core")
core.run_shinka_eval = lambda *a, **k: None
shinka.core = core
sys.modules["shinka"] = shinka
sys.modules["shinka.core"] = core
sys.path.insert(0, str(EX))

import data_loader  # noqa: E402

run_dir, end_iso, out_json = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
gens = sys.argv[4:]
END = datetime.fromisoformat(end_iso)


class FrozenDT(datetime):
    @classmethod
    def now(cls, tz=None):
        return END if tz is None else END.replace(tzinfo=tz)


data_loader.datetime = FrozenDT
data_loader.CACHE_DIR = Path(__file__).parent / "cache"
data_loader.CACHE_DIR.mkdir(exist_ok=True)

import pandas as pd  # noqa: E402
import requests  # noqa: E402

FUNDING = __import__("os").environ.get("FUNDING", "binance")


def binance_funding(symbol="BTC/USDT:USDT", since=None, limit=1000, force_refresh=False, exchange_name="okx"):
    """OKX keeps only ~3 months of funding history; Binance keeps years. Same columns."""
    if FUNDING == "none":
        return pd.DataFrame(columns=["datetime", "funding_rate"])
    if FUNDING == "okx":
        # OKX's own monthly archive (static.okx.com/cdn/okex/traderecords/swaprates/monthly/)
        fam = symbol.split("/")[0] + "-USDT-SWAP"
        files = sorted((Path(__file__).parent / "okx_funding").glob(f"{fam}-fundingrates-*.csv"))
        df = pd.concat([pd.read_csv(f) for f in files])
        df = pd.DataFrame({"datetime": pd.to_datetime(df["funding_time"], unit="ms", utc=True),
                           "funding_rate": df["funding_rate"].astype(float)})
        lo = pd.Timestamp(since, tz="UTC")
        return df[(df["datetime"] >= lo) & (df["datetime"] <= pd.Timestamp(END, tz="UTC"))].sort_values("datetime").reset_index(drop=True)
    sym = symbol.split("/")[0] + "USDT"
    cache = data_loader.CACHE_DIR / f"binance_funding_{sym}_{since}_{END:%Y%m%d}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    start = int(pd.Timestamp(since, tz="UTC").timestamp() * 1000)
    stop = int(pd.Timestamp(END, tz="UTC").timestamp() * 1000)
    rows = []
    while start < stop:
        r = requests.get("https://fapi.binance.com/fapi/v1/fundingRate",
                         params={"symbol": sym, "startTime": start, "endTime": stop, "limit": 1000}, timeout=30)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        start = batch[-1]["fundingTime"] + 1
        if len(batch) < 1000:
            break
    df = pd.DataFrame({"datetime": pd.to_datetime([b["fundingTime"] for b in rows], unit="ms", utc=True).floor("h").astype("datetime64[ns, UTC]"),
                       "funding_rate": [float(b["fundingRate"]) for b in rows]})
    df.to_parquet(cache)
    return df


data_loader.fetch_funding_rates = binance_funding
_merge = data_loader.merge_ohlcv_with_funding


def _merge_ns(ohlcv, funding):
    ohlcv = ohlcv.copy(); funding = funding.copy()
    ohlcv["datetime"] = ohlcv["datetime"].astype("datetime64[ns, UTC]")
    funding["datetime"] = pd.to_datetime(funding["datetime"], utc=True).astype("datetime64[ns, UTC]")
    return _merge(ohlcv, funding)


data_loader.merge_ohlcv_with_funding = _merge_ns
import evaluate_portfolio as ev  # noqa: E402

ev.fetch_multi_asset_futures_data = data_loader.fetch_multi_asset_futures_data
data = data_loader.fetch_multi_asset_futures_data(
    symbols=["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"],
    timeframe="1h", period="3mo", force_refresh=False, include_funding=True)
_end = pd.Timestamp(END, tz="UTC")
data = {k: v[v["datetime"] <= _end].reset_index(drop=True) for k, v in data.items()}
first = list(data.values())[0]
window = (str(first["datetime"].min()), str(first["datetime"].max()), len(first))

if not gens:
    gens = sorted((p.name for p in run_dir.glob("gen_*") if (p / "main.py").exists()),
                  key=lambda s: int(s.split("_")[1]))
import inspect, textwrap  # noqa: E402
_src = inspect.getsource(ev.run_evaluation)
_i = _src.index("    def calculate_robust_calmar_hybrid(")
_j = _src.index("\n    # Collect total fees from all assets")
_ns = {"np": ev.np}
exec(textwrap.dedent(_src[_i:_j]), _ns)
fitness_fn = _ns["calculate_robust_calmar_hybrid"]

res = {"window": window, "end": end_iso, "gens": {}}
for g in gens:
    prog = run_dir / g / "main.py"
    try:
        m, _ = ev.evaluate_portfolio_period(str(prog), data, "FULL")
        res["gens"][g] = {k: m.get(k) for k in (
            "portfolio_sharpe", "portfolio_annual_return_pct", "portfolio_max_dd_pct",
            "portfolio_total_return_pct")}
        fees = sum((m.get(f"assets_{a}", {}) or {}).get("total_fees_paid", 0) or 0 for a in ("btc", "eth", "sol"))
        res["gens"][g]["fees"] = fees
        res["gens"][g]["fitness"] = fitness_fn(
            m.get("portfolio_annual_return_pct", 0), m.get("portfolio_max_dd_pct", 0),
            total_fees_paid=fees, init_cash=10000.0, dd_target=15.0, penalty_strength=0.05, fee_target=0.03)
        res["gens"][g]["trades"] = sum(
            (m.get(f"assets_{a}", {}) or {}).get("total_trades", 0) or 0 for a in ("btc", "eth", "sol"))
    except Exception as e:  # a generation that crashes is data, not a reason to stop
        res["gens"][g] = {"error": f"{type(e).__name__}: {e}"[:300]}
out_json.write_text(json.dumps(res, indent=1, default=float))
print("window", window, "evaluated", len(res["gens"]))
