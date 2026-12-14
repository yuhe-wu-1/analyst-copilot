"""Cross-asset market facts: returns, basis-point changes, volatility, drawdown, correlation, curve,
point in time, FRED parsing, the agent tool and the snapshot report."""
import json
import math
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from copilot.analysis import markets as M
from copilot.analysis.facts import FactSheet
from copilot.analysis.verify import verify
from copilot.data import fred
from copilot.store import db

ET = ZoneInfo("America/New_York")
WATCH = {"prices": [{"symbol": "^GSPC", "name": "S&P 500", "asset_class": "Equities"},
                    {"symbol": "BTC-USD", "name": "Bitcoin", "asset_class": "Crypto"}],
         "fred": [{"id": "DGS10", "name": "10-year Treasury yield", "asset_class": "Rates", "unit": "pct"},
                  {"id": "DGS2", "name": "2-year Treasury yield", "asset_class": "Rates", "unit": "pct"},
                  {"id": "VIXCLS", "name": "VIX", "asset_class": "Volatility", "unit": "index"}],
         "pairs": [["BTC-USD", "^GSPC"]],
         "spreads": [{"name": "2s10s curve", "long": "DGS10", "short": "DGS2"}]}


def _db(tmp_path):
    """S&P on weekdays, Bitcoin every day, yields on weekdays, all through 2026-12-10."""
    con = db.connect(tmp_path / "t.duckdb")
    days = pd.date_range("2025-01-01", "2026-12-10", freq="D")
    wk = days[days.day_of_week < 5]
    rng = np.random.default_rng(0)
    spx = 5000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(wk))))
    btc = 90000 * np.exp(np.cumsum(rng.normal(0, 0.03, len(days))))
    spx[-1] = spx[-6] * 1.02                      # last weekday vs 7 days earlier: +2%
    rows = [("^GSPC", d, v) for d, v in zip(wk, spx)] + [("BTC-USD", d, v) for d, v in zip(days, btc)]
    px = pd.DataFrame([dict(ticker=t, date=d, open=v, high=v, low=v, close=v, adj_close=v, volume=0.0) for t, d, v in rows])
    db.save_prices(con, px)
    y10 = pd.Series(4.00, index=wk); y10.iloc[-1] = 4.18                 # +18 bp on the last day
    y2 = pd.Series(4.10, index=wk); y2.iloc[-1] = 4.05
    vix = pd.Series(15.0, index=wk); vix.iloc[-1] = 21.5
    ms = pd.concat([pd.DataFrame({"series_id": k, "date": s.index, "value": s.values})
                    for k, s in (("DGS10", y10), ("DGS2", y2), ("VIXCLS", vix))])
    db.save_macro_series(con, ms)
    return con


def test_price_return_and_rate_change_in_bp(tmp_path):
    data = M.load_series(_db(tmp_path), WATCH)
    spx = M.stats(data["^GSPC"])
    assert spx["changes"]["1W"][1] == pytest.approx(0.02)
    assert M.stats(data["DGS10"])["changes"]["1W"][1] == pytest.approx(18.0)       # basis points
    assert M.stats(data["VIXCLS"])["changes"]["1W"][1] == pytest.approx(6.5)       # index points


def test_crypto_volatility_uses_365_days(tmp_path):
    data = M.load_series(_db(tmp_path), WATCH)
    btc, spx = M.stats(data["BTC-USD"]), M.stats(data["^GSPC"])
    assert 0.3 < btc["vol"] < 0.9                 # ~3% a day x sqrt(365) ~ 57%
    assert 0.08 < spx["vol"] < 0.35               # ~1% a day x sqrt(252) ~ 16%


def test_drawdown_and_ytd(tmp_path):
    st = M.stats(M.load_series(_db(tmp_path), WATCH)["^GSPC"])
    assert st["drawdown"] <= 0 and st["high"][1] >= st["last"]
    assert st["changes"]["YTD"][0] == pd.Timestamp("2025-12-31")


def test_point_in_time(tmp_path):
    con = _db(tmp_path)
    before_close = datetime(2026, 12, 10, 15, 0, tzinfo=ET)
    data = M.load_series(con, WATCH, before_close)
    assert data["^GSPC"]["s"].index[-1] == pd.Timestamp("2026-12-09")   # today's close not yet in
    assert data["DGS10"]["s"].index[-1] == pd.Timestamp("2026-12-09")   # FRED: published later
    after_close = datetime(2026, 12, 10, 23, 0, tzinfo=ET)
    data = M.load_series(con, WATCH, after_close)
    assert data["^GSPC"]["s"].index[-1] == pd.Timestamp("2026-12-10")
    assert data["DGS10"]["s"].index[-1] == pd.Timestamp("2026-12-09")


def test_correlation_on_common_days_only():
    days = pd.date_range("2026-01-01", "2026-06-30", freq="D")
    a = pd.Series(np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, len(days)))), index=days)
    b = a[a.index.day_of_week < 5] * 2                                     # same moves, weekdays only
    c, n = M.correlation(a, b, days[-1])
    assert n < 91 and c > 0.5


def test_facts_curve_and_verifier(tmp_path):
    sheet = FactSheet("t", "t")
    M.add_facts(sheet, M.load_series(_db(tmp_path), WATCH), WATCH)
    labels = {f.label: f for f in sheet.facts}
    curve = next(f for f in sheet.facts if f.label.startswith("2s10s curve, on"))
    assert curve.display == "+13 bp"                                      # 4.18 - 4.05
    y10 = next(f for f in sheet.facts if f.label.startswith("10-year Treasury yield (DGS10), 1W"))
    assert y10.display == "+18 bp"
    text, rep = verify(f"The 10-year yield rose 18 bp [{y10.id}] and the curve steepened to +13 bp [{curve.id}].", sheet)
    assert not rep.removed
    text, rep = verify(f"The 10-year yield rose 40 bp [{y10.id}].", sheet)
    assert rep.removed                                                    # not what the fact says
    assert any("Correlation of daily returns, Bitcoin and S&P 500" in k for k in labels)


def test_fred_parse_and_fetch(tmp_path, monkeypatch):
    payload = {"observations": [{"date": "2026-12-08", "value": "4.10"}, {"date": "2026-12-09", "value": "."}]}
    assert fred.parse(payload, "DGS10")["value"].tolist() == [4.10]
    monkeypatch.setattr("copilot.config.STORE_DIR", tmp_path)
    calls = []
    got = fred.fetch("DGS10", pd.Timestamp("2026-01-01").date(), key="secret",
                     get=lambda u: calls.append(u) or json.dumps(payload).encode())
    assert len(got) == 1 and "secret" not in calls[0]                   # the key isn't in the cache key
    fred.fetch("DGS10", pd.Timestamp("2026-01-01").date(), key="secret", get=lambda u: 1 / 0)   # cached
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FRED_API_KEY"):
        fred.fetch("DGS2", pd.Timestamp("2026-01-01").date())


def test_agent_market_move_tool(tmp_path, monkeypatch):
    from copilot.analysis.agent_tools import Context, market_move
    monkeypatch.setattr(M, "load_watchlist", lambda path=M.WATCHLIST: WATCH)
    ctx = Context(_db(tmp_path), datetime(2026, 12, 10, 23, 0, tzinfo=ET))
    out = market_move(ctx, ["BTC-USD", "^GSPC", "DGS10"], "1W")
    assert "[F" in out and "Bitcoin (BTC-USD), 1W return" in out
    # FRED's December 10 value is published later, so as of December 10 the latest is December 9
    assert "10-year Treasury yield (DGS10), level on 2026-12-09: 4.00%" in out and "+18 bp" not in out
    assert market_move(ctx, ["DOGE-USD"]).startswith("ERROR: not on the watchlist")
    assert market_move(ctx, ["^GSPC"], "2W").startswith("ERROR: window")


def test_snapshot_report(tmp_path):
    from scripts import market_snapshot as S
    watch = {**WATCH, "prices": WATCH["prices"] + [{"symbol": "GC=F", "name": "Gold", "asset_class": "Commodities"}]}
    text, sheet = S.report(M.load_series(_db(tmp_path), watch), watch, None)
    assert "| S&P 500 (^GSPC) | Equities |" in text and "+2.0%" in text
    assert "**Largest moves this week:**" in text and "| 10-year Treasury yield (DGS10) | 4.18% |" in text
    assert "_Not loaded: GC=F." in text and len(sheet.facts) > 10


def test_correlation_matches_dates_before_taking_returns():
    """Regression: returns were taken before matching dates, so a weekday asset's Friday-to-Monday
    move was compared with Bitcoin's Sunday-to-Monday one. A weekday-only copy of the same series
    must correlate ~1."""
    days = pd.date_range("2026-01-01", "2026-06-30", freq="D")
    btc = pd.Series(np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.03, len(days)))), index=days)
    etf = btc[btc.index.day_of_week < 5] * 0.0006
    c, n = M.correlation(btc, etf, days[-1])
    assert c > 0.999


def test_latest_excludes_todays_unfinished_close(tmp_path, monkeypatch):
    """Regression: with no as-of date, today's intraday row was shown as a close."""
    con = _db(tmp_path)
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2026-12-10 11:00", tz=tz)))
    assert M.load_series(con, WATCH)["^GSPC"]["s"].index[-1] == pd.Timestamp("2026-12-09")


def _btc_and_etf():
    """Bitcoin every day to Sunday 2026-12-13; a spot ETF on weekdays to Friday 2026-12-11, at a
    fixed fraction of the bitcoin price."""
    days = pd.date_range("2025-06-01", "2026-12-13", freq="D")
    btc = pd.Series(90000 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.03, len(days)))), index=days)
    etf = btc[btc.index.day_of_week < 5] * 0.000565
    return ({"name": "Bitcoin", "asset_class": "Crypto", "kind": "price", "s": btc},
            {"name": "Spot ETF", "asset_class": "Crypto", "kind": "price", "s": etf})


def test_crypto_and_etf_measured_between_the_same_closes():
    """Regression: Bitcoin's 1-month window started on a Saturday and ended on a Sunday, the ETF's on
    weekdays, so the same asset showed different returns."""
    btc, etf = _btc_and_etf()
    data = {"BTC-USD": btc, "IBIT": etf}
    end = M.common_end(data)
    assert end == pd.Timestamp("2026-12-11")                   # the ETF's last close, a Friday
    a, b = M.stats(btc, end), M.stats(etf, end)
    assert a["last_date"] == b["last_date"] == end
    for w in ("1W", "1M", "3M", "YTD", "1Y"):
        assert a["changes"][w][0] == b["changes"][w][0]        # same start date
        assert a["changes"][w][1] == pytest.approx(b["changes"][w][1])


def test_window_starts_roll_back_to_a_weekday():
    btc, _ = _btc_and_etf()
    st = M.stats(btc, pd.Timestamp("2026-12-14"))              # a Monday
    assert st["changes"]["1M"][0] == pd.Timestamp("2026-11-13")   # 30 days back is a Saturday -> Friday


def test_one_volatility_method_for_every_asset():
    """Regression: Bitcoin used 365 days and its ETF 252, so the same price showed 84% and 68%."""
    btc, etf = _btc_and_etf()
    end = pd.Timestamp("2026-12-11")
    assert M.stats(btc, end)["vol"] == pytest.approx(M.stats(etf, end)["vol"])


def test_report_names_the_closes_used(tmp_path):
    from scripts import market_snapshot as S
    text, _ = S.report(M.load_series(_db(tmp_path), WATCH, datetime(2026, 12, 10, 23, 0, tzinfo=ET)), WATCH,
                       datetime(2026, 12, 10, 23, 0, tzinfo=ET))
    assert text.startswith("# Market snapshot, as of 2026-12-10: closes on 2026-12-10")





def test_snapshot_curve_table_dates_note_and_zero():
    from scripts import market_snapshot as S
    con = _db(tmp := __import__("pathlib").Path(__import__("tempfile").mkdtemp()))
    when = datetime(2026, 12, 10, 23, 0, tzinfo=ET)          # FRED's Dec 10 isn't out yet: Dec 9
    text, _ = S.report(M.load_series(con, WATCH, when), WATCH, when)
    assert "| Curve | Level | Date | 1W | 1M | YTD | 1Y |" in text
    assert "| 2s10s curve | -10 bp | 2026-12-09 |" in text      # 4.00 - 4.10 on Dec 9
    assert "_Dated 2026-12-09, before the prices' 2026-12-10: FRED publishes" in text
    assert M.fmt_signed_pct(-0.00003) == "0.0%" and M.fmt_signed_pct(-0.012) == "-1.2%"
