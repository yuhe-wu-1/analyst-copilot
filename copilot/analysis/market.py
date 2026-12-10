"""What the market is saying: price trends, volatility, drawdowns, performance vs a benchmark.

Deterministic. Uses only prices visible at `when` (see prices.visible_prices).
Returns use adj_close (splits and dividends included); the price level uses close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from copilot.data.prices import visible_prices

WINDOWS = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}   # trading days


def _returns(adj: np.ndarray) -> dict[str, float]:
    return {k: float(adj[-1] / adj[-1 - n] - 1) for k, n in WINDOWS.items() if len(adj) > n}


def market_snapshot(prices: pd.DataFrame, ticker: str, when, benchmark: str = "SPY") -> dict | None:
    p = visible_prices(prices, ticker, when)
    if len(p) < 30:
        return None
    adj, close = p["adj_close"].to_numpy(float), p["close"].to_numpy(float)
    out: dict = {"price": float(close[-1]), "price_date": p["date"].iloc[-1]}
    out.update({f"return_{k}": v for k, v in _returns(adj).items()})

    b = visible_prices(prices, benchmark, when)
    if len(b) > 30 and benchmark.upper() != ticker.upper():
        for k, v in _returns(b["adj_close"].to_numpy(float)).items():
            if f"return_{k}" in out:
                out[f"relative_{k}"] = out[f"return_{k}"] - v   # vs benchmark, in percentage points

    daily = np.diff(np.log(adj[-64:]))
    out["volatility_3m"] = float(daily.std(ddof=1) * np.sqrt(252))
    year = adj[-253:]
    out["max_drawdown_12m"] = float((year / np.maximum.accumulate(year) - 1).min())
    out["from_52w_high"] = float(close[-1] / close[-252:].max() - 1)
    out["avg_dollar_volume_3m"] = float((p["close"] * p["volume"]).iloc[-63:].mean()) if "volume" in p else float("nan")
    return out
