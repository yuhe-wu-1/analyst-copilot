"""Market moves across asset classes, calculated in code and returned as cited facts.

For each watchlist item (copilot/data/watchlist.json):
  prices (stocks, ETFs, indices, FX, futures, crypto): return over 1 week, 1 month, 3 months, year
      to date and 1 year; annualised volatility of daily returns over the last month; drawdown from
      the 1-year high
  rates and spreads (FRED, in percent): level, and change in basis points over the same windows
  index levels (the VIX): level, and change in points
plus pair correlations of daily returns over 3 months, and spreads between two series (the 2s10s
curve), in basis points.

Aligned across calendars: crypto trades every day, stocks on weekdays. So every asset is measured
between the same two weekday closes: the end is the latest weekday close (common_end), and a window
starts at the last weekday on or before its start date ("1 month" from Monday the 14th starts on
Friday the 13th, not Saturday the 14th, for Bitcoin and stocks alike). Volatility is likewise taken
from weekday-to-weekday returns for every asset (Bitcoin's Friday-to-Monday move counts as one day,
as it does for a stock) and annualised with 252 days, so a spot bitcoin ETF and bitcoin come out
alike. Daily closes are taken at different times (stocks 4 pm New York, crypto midnight UTC), which
daily data can't align further.

Point in time, as elsewhere: with an as-of moment, prices count only once that day's market has
closed (prices.price_cutoff); FRED values only if dated before the as-of date, since they're
published a day or more later. Windows are calendar windows ("1 month" = the last value on or
before 30 days earlier), so crypto, which trades every day, and stocks, which don't, line up.

Every number is a fact with an ID, so the model quotes and never calculates, and the verifier
checks it like any other figure.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from copilot.analysis.facts import FactSheet, fmt_pct

WATCHLIST = Path(__file__).resolve().parents[1] / "data" / "watchlist.json"
WINDOWS = [("1W", 7), ("1M", 30), ("3M", 91), ("YTD", None), ("1Y", 365)]
VOL_DAYS, CORR_DAYS, HIGH_DAYS = 30, 91, 365


def fmt_bp(v: float) -> str:
    return f"{v:+.0f} bp"


def fmt_points(v: float) -> str:
    return f"{v:+.1f} points"


def fmt_level(v: float) -> str:
    return f"{v:,.2f}"


def fmt_signed_pct(v: float) -> str:
    if round(v * 100, 1) == 0:
        return "0.0%"            # not "-0.0%" for a tiny fall
    return f"{v * 100:+.1f}%"


def load_watchlist(path: Path = WATCHLIST) -> dict:
    return json.loads(Path(path).read_text())


def _cutoffs(when):
    """(price cutoff, FRED cutoff) as naive dates: rows dated before these were known at `when`."""
    from copilot.data.prices import price_cutoff
    if when is None:
        # "Latest" means now: today's row only counts once today's market has closed, so an
        # unfinished intraday price is never presented as a close.
        when = pd.Timestamp.now(tz="America/New_York")
    ts = pd.Timestamp(when)
    day = (ts.tz_convert("America/New_York") if ts.tzinfo else ts).tz_localize(None).normalize()
    return price_cutoff(when), day


def load_series(con, watch: dict, when=None) -> dict[str, dict]:
    """{symbol or FRED id: {"name", "asset_class", "kind": price|rate|index, "s": date-indexed values}}
    as known at `when`."""
    from copilot.store import db
    px_cut, fred_cut = _cutoffs(when)
    out = {}
    syms = [p["symbol"] for p in watch.get("prices", [])]
    if syms:
        px = db.load_prices(con, syms)
        for p in watch["prices"]:
            sub = px[(px["ticker"] == p["symbol"].upper()) & (px["date"] < px_cut)].sort_values("date")
            if len(sub):
                col = sub["adj_close"].where(sub["adj_close"].notna(), sub["close"])
                out[p["symbol"]] = {"name": p["name"], "asset_class": p["asset_class"], "kind": "price",
                                    "s": pd.Series(col.values, index=pd.DatetimeIndex(sub["date"])).dropna()}
    ids = [f["id"] for f in watch.get("fred", [])]
    ms = db.load_macro_series(con, ids)
    for f in watch.get("fred", []):
        sub = ms[(ms["series_id"] == f["id"]) & (ms["date"] < fred_cut)].sort_values("date")
        if len(sub):
            out[f["id"]] = {"name": f["name"], "asset_class": f["asset_class"],
                            "kind": "rate" if f.get("unit") == "pct" else "index",
                            "s": pd.Series(sub["value"].values, index=pd.DatetimeIndex(sub["date"]))}
    return out


def value_at(s: pd.Series, d: pd.Timestamp):
    """(date, value) of the last observation on or before `d`, or None."""
    before = s[s.index <= d]
    return (before.index[-1], float(before.iloc[-1])) if len(before) else None


def weekday_on_or_before(d: pd.Timestamp) -> pd.Timestamp:
    d = pd.Timestamp(d).normalize()
    while d.day_of_week >= 5:
        d -= pd.Timedelta(days=1)
    return d


def common_end(data: dict[str, dict]) -> pd.Timestamp | None:
    """The date every asset is measured to: the latest close of the weekday-traded assets (so crypto
    is read on the same day as stocks), or, if only crypto is loaded, the latest weekday it traded."""
    weekday = [v["s"].index[-1] for v in data.values() if not (v["s"].index.day_of_week >= 5).any()]
    if weekday:
        return max(weekday)
    ends = [v["s"].index[-1] for v in data.values()]
    return weekday_on_or_before(max(ends)) if ends else None


def _start(s: pd.Series, window: str, days: int | None, end: pd.Timestamp):
    target = pd.Timestamp(end.year - 1, 12, 31) if window == "YTD" else end - pd.Timedelta(days=days)
    return value_at(s, weekday_on_or_before(target))


def weekday_returns(s: pd.Series) -> pd.Series:
    """Log returns between consecutive weekday closes: weekend prices are dropped first, so a
    7-day-a-week asset is measured like a stock."""
    wk = s[s.index.day_of_week < 5]
    return np.log(wk).diff().dropna()


def stats(item: dict, end: pd.Timestamp | None = None) -> dict:
    """Level at `end` (default: the item's own last date), changes over each window ending there,
    and for prices volatility and drawdown."""
    s = item["s"]
    if end is not None:
        s = s[s.index <= end]
        if s.empty:
            return {"last_date": None, "last": None, "changes": {}}
    last_d, last_v = s.index[-1], float(s.iloc[-1])
    out = {"last_date": last_d, "last": last_v, "changes": {}}
    for w, days in WINDOWS:
        st = _start(s, w, days, last_d)
        if st is None or st[0] >= last_d:
            continue
        d0, v0 = st
        if item["kind"] == "price":
            if v0:
                out["changes"][w] = (d0, last_v / v0 - 1)
        elif item["kind"] == "rate":
            out["changes"][w] = (d0, (last_v - v0) * 100)          # percent -> basis points
        else:
            out["changes"][w] = (d0, last_v - v0)
    if item["kind"] == "price":
        r = weekday_returns(s)
        recent = r[r.index > last_d - pd.Timedelta(days=VOL_DAYS)]
        if len(recent) >= 10:
            out["vol"] = float(recent.std() * math.sqrt(252))          # weekday returns, every asset
        year = s[s.index > last_d - pd.Timedelta(days=HIGH_DAYS)]
        if len(year):
            out["high"] = (year.idxmax(), float(year.max()))
            out["drawdown"] = last_v / float(year.max()) - 1
    return out


def correlation(a: pd.Series, b: pd.Series, end: pd.Timestamp, days: int = CORR_DAYS):
    """(correlation of daily returns, number of common days) over `days` up to `end`; None if fewer
    than 20. Prices are matched on the days both traded BEFORE returns are taken: Bitcoin trades
    every day and a stock doesn't, so a stock's Monday return covers Friday to Monday, and must be
    compared with Bitcoin's Friday-to-Monday move, not its Sunday-to-Monday one."""
    lv = pd.concat([a, b], axis=1, join="inner").dropna()
    lv = lv[(lv.index > end - pd.Timedelta(days=days)) & (lv.index <= end)]
    r = np.log(lv).diff().dropna()
    return (float(r.iloc[:, 0].corr(r.iloc[:, 1])), len(r)) if len(r) >= 20 else None


def add_facts(sheet: FactSheet, data: dict[str, dict], watch: dict, windows=("1W", "1M", "YTD")) -> dict:
    """Add market facts for every loaded item, pair and spread. Returns {symbol: stats}."""
    src_px, src_fred = "daily closes (yfinance)", "FRED"
    all_stats = {}
    end = common_end({k: v for k, v in data.items() if v["kind"] == "price"}) or common_end(data)
    for sym, item in data.items():
        st = stats(item, end if item["kind"] == "price" else None)
        all_stats[sym] = st
        if st["last"] is None:
            continue
        src = src_px if item["kind"] == "price" else src_fred
        label = f"{item['name']} ({sym})"
        lvl_fmt = (lambda v: f"{v:.2f}%") if item["kind"] == "rate" else fmt_level
        sheet.add("Markets: levels", f"{label}, level on {st['last_date']:%Y-%m-%d}", st["last"], lvl_fmt, src)
        for w in windows:
            if w in st["changes"]:
                d0, v = st["changes"][w]
                fmt = {"price": fmt_signed_pct, "rate": fmt_bp, "index": fmt_points}[item["kind"]]
                what = "return" if item["kind"] == "price" else "change"
                sheet.add(f"Markets: {w}", f"{label}, {w} {what} from {d0:%Y-%m-%d} to {st['last_date']:%Y-%m-%d}",
                          v, fmt, f"calculated from {src}")
        if "vol" in st:
            sheet.add("Markets: risk", f"{label}, annualised volatility of daily returns, last {VOL_DAYS} days",
                      st["vol"], fmt_pct, f"calculated from {src_px}")
        if "drawdown" in st:
            sheet.add("Markets: risk", f"{label}, change from its 1-year high of {st['high'][1]:,.2f} "
                      f"on {st['high'][0]:%Y-%m-%d}", st["drawdown"], fmt_signed_pct, f"calculated from {src_px}")
    for a, b in watch.get("pairs", []):
        if a in data and b in data:
            end = min(data[a]["s"].index[-1], data[b]["s"].index[-1])
            c = correlation(data[a]["s"], data[b]["s"], end)
            if c:
                sheet.add("Markets: correlation", f"Correlation of daily returns, {data[a]['name']} and {data[b]['name']}, "
                          f"{CORR_DAYS} days to {end:%Y-%m-%d} ({c[1]} common days)", c[0],
                          lambda v: f"{v:+.2f}", f"calculated from {src_px}")
    for sp in watch.get("spreads", []):
        lo, sh = data.get(sp["long"]), data.get(sp["short"])
        if lo and sh:
            diff = (lo["s"] - sh["s"]).dropna() * 100
            if len(diff):
                item = {"kind": "index", "s": diff}
                st = stats(item)
                sheet.add("Markets: levels", f"{sp['name']}, on {st['last_date']:%Y-%m-%d}", st["last"],
                          lambda v: f"{v:+.0f} bp", f"calculated from {src_fred}")
                for w in windows:
                    if w in st["changes"]:
                        d0, v = st["changes"][w]
                        sheet.add(f"Markets: {w}", f"{sp['name']}, {w} change from {d0:%Y-%m-%d}", v, fmt_bp,
                                  f"calculated from {src_fred}")
    return all_stats
