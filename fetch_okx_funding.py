"""Download OKX's public monthly funding-rate archive for BTC/ETH/SOL-USDT-SWAP into okx_funding/.

The same endpoint the page https://www.okx.com/historical-data uses; at most 6 months per request.
"""
import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

OUT = Path(__file__).parent / "okx_funding"
OUT.mkdir(exist_ok=True)
API = "https://www.okx.com/priapi/v5/broker/public/trade-data/download-link"
CHUNKS = [((2025, 7), (2025, 12)), ((2026, 1), (2026, 6)), ((2026, 7), (2026, 11))]


def ms(y, m):
    return str(int(datetime(y, m, 1, tzinfo=timezone.utc).timestamp() * 1000))


for (a, b) in CHUNKS:
    body = {"module": "3", "instType": "SWAP",
            "instQueryParam": {"instFamilyList": ["BTC-USDT", "ETH-USDT", "SOL-USDT"]},
            "dateQuery": {"dateAggrType": "monthly", "begin": ms(*a), "end": ms(*b)}}
    d = requests.post(API, json=body, timeout=60).json()
    for g in d["data"]["details"]:
        for f in g.get("groupDetails", []) or [g]:
            z = requests.get(f["url"].split("?")[0], timeout=60).content
            zipfile.ZipFile(io.BytesIO(z)).extractall(OUT)
            print(f["filename"])
