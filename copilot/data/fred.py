"""FRED (Federal Reserve Bank of St. Louis) series: yields, policy rates, credit spreads, the VIX.

Free with an API key (fred.stlouisfed.org -> My Account -> API Keys), set as FRED_API_KEY. Responses
are cached for a day under store/cache, like SEC downloads; the key is never part of the cache key.

Point in time: a FRED daily value for date D is published on a later day (yields the next business
day), so the market tools only use values dated strictly before the as-of date. Market series like
yields and spreads aren't revised. Revised macro series (CPI, payrolls) would need ALFRED vintages,
which this doesn't do: keep them out of the watchlist until it does.
"""
from __future__ import annotations

import json
import os
import time
from datetime import date

import pandas as pd

from copilot import config

URL = ("https://api.stlouisfed.org/fred/series/observations?series_id={sid}&file_type=json"
       "&observation_start={start}")
TTL = 86_400


def api_key() -> str:
    return os.getenv("FRED_API_KEY", "").strip().strip('"')


def parse(payload: dict, series_id: str) -> pd.DataFrame:
    """FRED's JSON observations as rows; '.' means no value that day (a holiday)."""
    rows = [(series_id, pd.Timestamp(o["date"]), float(o["value"]))
            for o in payload.get("observations", []) if o.get("value") not in (None, "", ".")]
    return pd.DataFrame(rows, columns=["series_id", "date", "value"])


def fetch(series_id: str, start: date, key: str | None = None, get=None) -> pd.DataFrame:
    """One series since `start`. `get(url) -> bytes` can be swapped in tests."""
    from copilot.data.http import DiskCache
    key = key or api_key()
    if not key:
        raise RuntimeError("Set FRED_API_KEY in .env (free from fred.stlouisfed.org) to load FRED series.")
    url = URL.format(sid=series_id, start=start.isoformat())
    cache = DiskCache(config.STORE_DIR / "cache")
    body = cache.get(url, ttl_seconds=TTL)
    if body is None:
        if get is None:
            import requests

            def get(u):
                for attempt in range(4):
                    r = requests.get(u + f"&api_key={key}", timeout=30)
                    if r.status_code in (429, 500, 502, 503) and attempt < 3:
                        time.sleep(2 ** attempt)
                        continue
                    r.raise_for_status()
                    return r.content
        body = get(url)
        cache.put(url, body)
    return parse(json.loads(body), series_id)
