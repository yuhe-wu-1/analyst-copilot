from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from copilot.analysis.market import market_snapshot

ET = ZoneInfo("America/New_York")
DAYS = pd.bdate_range("2024-01-01", periods=300)


def prices(ticker, path):
    return pd.DataFrame({"ticker": ticker, "date": DAYS[:len(path)], "close": path, "adj_close": path,
                         "volume": 1_000.0})


def test_returns_relative_and_drawdown():
    stock = np.concatenate([np.linspace(100, 200, 200), np.linspace(200, 150, 100)])   # up, then -25%
    bench = np.linspace(100, 110, 300)
    px = pd.concat([prices("ABC", stock), prices("SPY", bench)])
    s = market_snapshot(px, "ABC", datetime(2025, 3, 1, 12, tzinfo=ET))
    assert s["price"] == pytest.approx(150)
    assert s["return_1m"] == pytest.approx(stock[-1] / stock[-22] - 1)
    assert s["relative_1m"] == pytest.approx(s["return_1m"] - (bench[-1] / bench[-22] - 1))
    assert s["max_drawdown_12m"] == pytest.approx(-0.25)
    assert s["from_52w_high"] == pytest.approx(-0.25)


def test_only_visible_prices_used():
    px = prices("ABC", np.linspace(100, 200, 300))
    mid = DAYS[150]
    before_close = datetime(mid.year, mid.month, mid.day, 12, tzinfo=ET)
    s = market_snapshot(px, "ABC", before_close)
    assert s["price_date"] == DAYS[149]        # that day's close isn't known yet at noon


def test_too_little_history():
    assert market_snapshot(prices("ABC", np.ones(10)), "ABC", datetime(2026, 1, 1, tzinfo=ET)) is None
