import json
import time
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from copilot.data.edgar import Edgar, Filing, parse_acceptance
from copilot.data.http import DiskCache, RateLimiter
from copilot.data.prices import close_as_of, event_session

ET = ZoneInfo("America/New_York")


def test_rate_limiter_spaces_requests():
    lim = RateLimiter(20)  # 50 ms apart
    t0 = time.monotonic()
    for _ in range(6):
        lim.wait()
    assert time.monotonic() - t0 >= 0.24


def test_cache_roundtrip_and_ttl(tmp_path):
    c = DiskCache(tmp_path)
    c.put("https://x", b"hello")
    assert c.get("https://x") == b"hello"
    assert c.get("https://x", ttl_seconds=3600) == b"hello"
    meta = next(tmp_path.rglob("*.meta.json"))
    m = json.loads(meta.read_text())
    m["fetched_at"] = "2000-01-01T00:00:00+00:00"
    meta.write_text(json.dumps(m))
    assert c.get("https://x", ttl_seconds=3600) is None   # expired
    assert c.get("https://x") == b"hello"                 # no TTL = immutable document


def test_parse_acceptance_eastern():
    utc = parse_acceptance("2024-11-01T16:01:36.000Z", wallclock_is_eastern=True)
    assert utc == datetime(2024, 11, 1, 20, 1, 36, tzinfo=timezone.utc)  # EDT = UTC-4
    assert utc.astimezone(ET).hour == 16


def _filing(items="2.02,9.01", form="8-K"):
    return Filing(cik=320193, ticker="AAPL", accession_no="0000320193-24-000120", form=form,
                  filing_date=date(2024, 10, 31), report_date=date(2024, 10, 31),
                  accepted_at=datetime(2024, 10, 31, 20, 30, tzinfo=timezone.utc),
                  primary_document="aapl-20241031.htm", items=items, is_xbrl=True)


def test_filing_urls_and_earnings_flag():
    f = _filing()
    assert f.url.endswith("/320193/000032019324000120/aapl-20241031.htm")
    assert f.is_earnings_release
    assert not _filing(items="5.02").is_earnings_release


class FakeClient:
    def __init__(self, pages):
        self.pages = pages

    def get_text(self, url, ttl_seconds=None):
        return self.pages[url]

    def get_bytes(self, url, ttl_seconds=None, snapshot=False):
        return self.pages[url].encode()


def test_exhibit_parsing_finds_press_release():
    f = _filing()
    index_html = """<table class="tableFile">
      <tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
      <tr><td>1</td><td>8-K</td><td><a href="/ix?doc=/Archives/edgar/data/320193/000032019324000120/aapl-20241031.htm">aapl-20241031.htm</a></td><td>8-K</td><td>30000</td></tr>
      <tr><td>2</td><td>Press release</td><td><a href="/Archives/edgar/data/320193/000032019324000120/a8-kex991.htm">a8-kex991.htm</a></td><td>EX-99.1</td><td>90000</td></tr>
    </table>"""
    pr_url = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000120/a8-kex991.htm"
    ed = Edgar(FakeClient({f.index_url: index_html, pr_url: "<p>Apple reports fourth quarter results</p>"}))
    ex = ed.exhibits(f)
    assert ex[0]["url"].startswith("https://www.sec.gov/Archives/")   # viewer link unwrapped
    assert b"fourth quarter" in ed.press_release(f)


DAYS = pd.DatetimeIndex(pd.to_datetime(["2024-10-31", "2024-11-01", "2024-11-04"]))


def test_event_session_after_close_rolls_forward():
    after_close = datetime(2024, 10, 31, 16, 30, tzinfo=ET)
    assert event_session(after_close, DAYS) == pd.Timestamp("2024-11-01")


def test_event_session_intraday_same_day():
    morning = datetime(2024, 10, 31, 8, 0, tzinfo=ET)
    assert event_session(morning, DAYS) == pd.Timestamp("2024-10-31")


def test_event_session_weekend_rolls_to_monday():
    saturday = datetime(2024, 11, 2, 10, 0, tzinfo=ET)
    assert event_session(saturday, DAYS) == pd.Timestamp("2024-11-04")


def test_close_as_of_respects_market_close():
    px = pd.DataFrame({"ticker": "AAPL", "date": DAYS, "close": [10.0, 11.0, 12.0], "adj_close": [10.0, 11.0, 12.0]})
    assert close_as_of(px, "AAPL", datetime(2024, 11, 1, 12, 0, tzinfo=ET)) == 10.0  # before close: yesterday's
    assert close_as_of(px, "AAPL", datetime(2024, 11, 1, 17, 0, tzinfo=ET)) == 11.0  # after close: today's


# --- API key handling -------------------------------------------------------------------------

REAL = "sk-ant-api03-" + "x" * 60


def test_placeholder_key_counts_as_missing_and_typed_key_is_saved(tmp_path, monkeypatch):
    import builtins, getpass, sys
    from copilot.analysis import llm
    env = tmp_path / ".env"
    env.write_text("SEC_USER_AGENT=me me@x.com\nANTHROPIC_API_KEY=your-key-here\n")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "your-key-here")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": REAL)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "y")
    assert llm.get_api_key(env) == REAL
    text = env.read_text()
    assert text.count("ANTHROPIC_API_KEY") == 1 and f"ANTHROPIC_API_KEY={REAL}" in text
    assert "SEC_USER_AGENT=me me@x.com" in text            # other settings untouched


def test_real_key_is_used_without_asking_and_no_terminal_raises(monkeypatch):
    import sys
    import pytest as _pytest
    from copilot.analysis import llm
    monkeypatch.setenv("ANTHROPIC_API_KEY", REAL)
    assert llm.get_api_key() == REAL
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with _pytest.raises(RuntimeError):
        llm.get_api_key()


def test_sample_gets_its_own_cache_entry_and_sample_zero_keeps_the_original_key():
    import hashlib, json
    from copilot.analysis.llm import AnthropicLLM
    def make(sample):
        x = AnthropicLLM.__new__(AnthropicLLM)      # skip __init__: no SDK or key needed
        x.model, x.sample = "m", sample
        return x
    original = "llm:" + hashlib.sha256(json.dumps(
        {"model": "m", "system": "s", "user": "u", "tool": {"t": 1}}, sort_keys=True).encode()).hexdigest()
    assert make(0)._key("s", "u", {"t": 1}) == original          # existing cache still hits
    assert make(2)._key("s", "u", {"t": 1}) != original          # a repeat run is really re-asked
    assert "temperature" not in AnthropicLLM.__dataclass_fields__  # the SDK no longer accepts it


def test_every_argument_we_send_is_accepted_by_the_installed_sdk(monkeypatch):
    """Guards against SDK changes like the removal of `temperature`: call the real client method
    with the exact arguments the project builds, stopping just before the network request."""
    import inspect
    import pytest as _pytest
    anthropic = _pytest.importorskip("anthropic")
    from copilot.analysis import llm
    monkeypatch.setenv("ANTHROPIC_API_KEY", REAL)
    client = llm.AnthropicLLM.__new__(llm.AnthropicLLM)
    client.model, client.max_tokens, client.sample = "m", 10, 0
    client.cache, client.usage = type("NoCache", (), {"get": lambda s, k: None, "put": lambda s, k, v: None})(), llm.Usage()
    real = anthropic.Anthropic(api_key=REAL)
    accepted = set(inspect.signature(real.messages.create).parameters)
    seen = []
    class Spy:
        def create(self, **kw):
            seen.append(set(kw))
            raise RuntimeError("stop before the network")
    client._client = type("C", (), {"messages": Spy()})()
    for call in (lambda: client.call_tool("s", "u", {"name": "t", "input_schema": {"type": "object"}}),
                 lambda: client.call_text("s", "u")):
        with _pytest.raises(RuntimeError, match="stop before"):
            call()
    for kw in seen:
        assert kw <= accepted, f"SDK {anthropic.__version__} doesn't accept: {kw - accepted}"


def test_cut_off_answers_raise_and_are_not_cached(monkeypatch):
    import pytest as _pytest
    from copilot.analysis import llm
    stored = {}
    client = llm.AnthropicLLM.__new__(llm.AnthropicLLM)
    client.model, client.max_tokens, client.sample, client.usage = "m", 10, 0, llm.Usage()
    client.cache = type("C", (), {"get": lambda s, k: None, "put": lambda s, k, v: stored.update({k: v})})()
    resp = type("R", (), {"stop_reason": "max_tokens", "content": [],
                          "usage": type("U", (), {"input_tokens": 1, "output_tokens": 10})()})()
    client._client = type("X", (), {"messages": type("M", (), {"create": lambda self, **kw: resp})()})()
    with _pytest.raises(RuntimeError, match="cut off"):
        client.call_text("s", "u")
    assert not stored                          # never cached, so the next run tries again


def test_filing_documents_read_from_the_index_page():
    from datetime import date, datetime, timezone
    from copilot.data.edgar import Edgar, Filing
    index = """<table class="tableFile" summary="Document Format Files">
      <tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
      <tr><td>1</td><td>10-K</td><td><a href="/ix?doc=/Archives/edgar/data/51143/000005114326000010/ibm-20251231.htm">ibm-20251231.htm</a> iXBRL</td><td>10-K</td><td>1077191</td></tr>
      <tr><td>2</td><td>EX-13</td><td><a href="/Archives/edgar/data/51143/000005114326000010/ibm-ex13.htm">ibm-ex13.htm</a></td><td>EX-13</td><td>3000000</td></tr>
    </table>"""
    ed = Edgar.__new__(Edgar)
    ed.client = type("C", (), {"get_text": lambda self, url, ttl_seconds=None: index})()
    f = Filing("0000051143-26-000010", 51143, "IBM", "10-K", date(2026, 2, 24), date(2025, 12, 31),
               datetime(2026, 2, 24, tzinfo=timezone.utc), "ibm-20251231.htm", "", True)
    assert ed.documents(f) == [
        ("10-K", "https://www.sec.gov/Archives/edgar/data/51143/000005114326000010/ibm-20251231.htm"),
        ("EX-13", "https://www.sec.gov/Archives/edgar/data/51143/000005114326000010/ibm-ex13.htm")]
