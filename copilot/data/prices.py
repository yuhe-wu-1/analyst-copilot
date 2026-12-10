"""Daily prices, stock splits, and market-session timing.

Note on price units: yfinance's "close" is adjusted for splits (not dividends) and "adj_close" for
both. So historical price LEVELS are in today's share units, not what was on screen at the time.
That is fine as long as share counts are converted to the same units: valuation.py multiplies
reported share counts by every split that happened after they were reported. Returns use adj_close.
"""
from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
MARKET_CLOSE = time(16, 0)


def download_prices(tickers: list[str], start: date, end: date | None = None) -> pd.DataFrame:
    """Long format: ticker, date, open, high, low, close, adj_close, volume."""
    import yfinance as yf  # imported lazily so tests and other modules don't need it

    def fetch(batch):
        # threads=False: parallel downloads collide on yfinance's own cache ("database is locked").
        return yf.download(tickers=batch, start=str(start), end=str(end) if end else None,
                           auto_adjust=False, group_by="ticker", progress=False, threads=False)

    def extract(raw, t):
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            if t not in raw.columns.get_level_values(0):
                return None
            raw = raw[t]
        raw = raw.dropna(how="all")
        return None if raw.empty else raw

    raw = fetch(tickers)
    subs = {t: extract(raw, t) for t in tickers}
    for t in [t for t, sub in subs.items() if sub is None]:     # retry failures one at a time
        subs[t] = extract(fetch([t]), t)
        if subs[t] is None:
            print(f"  prices: no data for {t}")

    frames = []
    for t, sub in subs.items():
        if sub is None:
            continue
        frames.append(pd.DataFrame({
            "ticker": t.upper(),
            "date": pd.to_datetime(sub.index).tz_localize(None).normalize(),
            "open": sub["Open"].values,
            "high": sub["High"].values,
            "low": sub["Low"].values,
            "close": sub["Close"].values,
            "adj_close": sub["Adj Close"].values,
            "volume": sub["Volume"].values,
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def trading_days(prices: pd.DataFrame, calendar_ticker: str = "SPY") -> pd.DatetimeIndex:
    """Trading calendar taken from a liquid ticker's price history."""
    sub = prices[prices["ticker"] == calendar_ticker]
    if sub.empty:
        sub = prices
    return pd.DatetimeIndex(sorted(sub["date"].unique()))


def event_session(accepted_at: datetime, days: pd.DatetimeIndex) -> pd.Timestamp | None:
    """First trading session in which the market could react to a filing.

    Accepted before 16:00 ET on a trading day -> that day. Otherwise -> next trading day.
    """
    local = accepted_at.astimezone(ET)
    d = pd.Timestamp(local.date())
    if local.time() >= MARKET_CLOSE or d not in days:
        later = days[days > d]
    else:
        later = days[days >= d]
    return later[0] if len(later) else None


def price_cutoff(when) -> pd.Timestamp:
    """Prices dated before this (naive) date were visible at `when`. Today's close only counts
    once the market has closed."""
    ts = pd.Timestamp(when)
    local = ts.tz_convert(ET) if ts.tzinfo else ts
    day = local.normalize()
    cutoff = day if local.time() < MARKET_CLOSE else day + pd.Timedelta(days=1)
    return cutoff.tz_localize(None) if cutoff.tzinfo else cutoff


def visible_prices(prices: pd.DataFrame, ticker: str, when) -> pd.DataFrame:
    sub = prices[(prices["ticker"] == ticker.upper()) & (prices["date"] < price_cutoff(when))]
    return sub.sort_values("date").reset_index(drop=True)


def close_as_of(prices: pd.DataFrame, ticker: str, when: datetime, adjusted: bool = False) -> float | None:
    """Last close an investor could have seen at `when`."""
    sub = visible_prices(prices, ticker, when)
    if sub.empty:
        return None
    return float(sub.iloc[-1]["adj_close" if adjusted else "close"])


def download_splits(tickers: list[str]) -> pd.DataFrame:
    """Stock split history: ticker, date, ratio (4.0 = a 4-for-1 split)."""
    import yfinance as yf

    rows = []
    for t in tickers:
        for d, ratio in yf.Ticker(t).splits.items():
            d = pd.Timestamp(d)
            rows.append({"ticker": t.upper(),
                         "date": (d.tz_localize(None) if d.tzinfo else d).normalize(),
                         "ratio": float(ratio)})
    return pd.DataFrame(rows, columns=["ticker", "date", "ratio"])
