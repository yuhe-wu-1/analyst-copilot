"""Time windows: parsing time phrases, resolving them per company, defaults, and earlier bug fixes."""
import pandas as pd
import pytest

from copilot.analysis import periods, qa, rag
from copilot.analysis.periods import fiscal_label, nominal_end, parse_time, resolve, strip_period
from copilot.analysis.rag import Chunk

ANCHOR = pd.Timestamp("2025-11-15")

# Three fiscal calendars. Dates are real-looking period ends; text is invented.
FILINGS = [
    # Microsoft: fiscal year ends June 30
    ("MSFT", "10-K", "2024-06-30"), ("MSFT", "10-Q", "2024-09-30"), ("MSFT", "10-Q", "2024-12-31"),
    ("MSFT", "10-Q", "2025-03-31"), ("MSFT", "10-K", "2025-06-30"), ("MSFT", "10-Q", "2025-09-30"),
    # Apple: 52/53-week year ending the last Saturday of September
    ("AAPL", "10-K", "2024-09-28"), ("AAPL", "10-Q", "2024-12-28"), ("AAPL", "10-Q", "2025-03-29"),
    ("AAPL", "10-Q", "2025-06-28"), ("AAPL", "10-K", "2025-09-27"),
    # Walmart: fiscal year ends January 31
    ("WMT", "10-K", "2024-01-31"), ("WMT", "10-Q", "2024-04-30"), ("WMT", "10-Q", "2024-07-31"),
    ("WMT", "10-Q", "2024-10-31"), ("WMT", "10-K", "2025-01-31"),
]


def _accn(t, form, d):
    return f"{t}-{form}-{d}"


def _corpus(extra=()):
    chunks = [Chunk(f"{_accn(t, f, d)}:mdna:0", t, f, pd.Timestamp(d), "mdna",
                    "Gross margin percentage changed, driven by cloud infrastructure costs.", _accn(t, f, d))
              for t, f, d in FILINGS]
    return chunks + list(extra)


def _ends(pf, ticker):
    return sorted({f"{c.report_date:%Y-%m-%d}" for c in pf.kept if c.ticker == ticker})


def _win(q, ticker="MSFT", **kw):
    return _ends(resolve(_corpus(), q, ANCHOR, temporal=bool(rag.TEMPORAL_RE.search(q)), **kw), ticker)


# ---- parsing -------------------------------------------------------------------------------------

@pytest.mark.parametrize("q, want", [
    ("In 2022, what did they say about margins?", "fiscal 2022"),        # comma after the year (was missed)
    ("margins in FY'22", "fiscal 2022"),
    ("margins in calendar 2023", "calendar 2023"),
    ("margins before 2023", "fiscal 2022 and earlier"),                  # was misread as "in 2023"
    ("margins prior to fiscal 2023", "fiscal 2022 and earlier"),
    ("margins pre-2023", "fiscal 2022 and earlier"),
    ("margins until 2023", "fiscal 2023 and earlier"),
    ("margins after 2022", "fiscal 2023 onward"),
    ("margins since FY22", "fiscal 2022 onward"),
    ("margins between 2021 and 2023", "fiscal 2021-2023"),
    ("margins in the 2010s", "fiscal 2010-2019"),                        # was read as fiscal 2010
    ("margins in the early 2020s", "fiscal 2020-2023"),
    ("margins in the late 2010s", "fiscal 2017-2019"),
    ("margins in Q3 FY24", "Q3 fiscal 2024"),
    ("margins in 3Q24", "Q3 fiscal 2024"),
    ("margins in the third quarter of fiscal 2024", "Q3 fiscal 2024"),
    ("margins in the last quarter of 2024", "Q4 fiscal 2024"),
    ("margins in H1 2024", "H1 fiscal 2024"),
    ("margins in 1H24", "H1 fiscal 2024"),
    ("margins in the second half of fiscal 2024", "H2 fiscal 2024"),
    ("margins in March 2025", "the quarter containing 2025-03-15"),
    ("margins in March", "the quarter containing the latest March"),
    ("margins as of March 31, 2025", "the latest period ending by 2025-03-31"),
    ("margins on 2025-03-31", "the quarter containing 2025-03-31"),
    ("margins on 3/31/2025", "the quarter containing 2025-03-31"),
    ("margins on 31 March 2025", "the quarter containing 2025-03-31"),
    ("margins in the quarter ended March 31, 2025", "the 3 months ended 2025-03-31"),
    ("margins in the six months ended March 31, 2025", "the 6 months ended 2025-03-31"),
    ("margins for the fiscal year ended June 30, 2025", "the 12 months ended 2025-06-30"),
    ("margins since March 2024", "periods from 2024-03-01 onward"),
    ("margins before April 2025", "periods through 2025-03-31"),
    ("margins between January 2024 and June 2025", "periods from 2024-01-01 through 2025-06-30"),
    ("margins in the week of March 10, 2025", "the quarter containing 2025-03-10"),
    ("margins in the December quarter", "the December quarter"),
    ("margins in the December 2024 quarter", "the December 2024 quarter"),
    ("margins in the holiday quarter", "the holiday quarter (the fiscal quarter containing December 25)"),
    ("margins last quarter", "the latest filing"),
    ("margins in the latest 10-K", "the latest annual report"),
    ("margins in the latest 10-Q", "the latest quarterly report"),
    ("margins over the past 6 months", "the latest 2 quarterly periods"),
    ("margins over the trailing twelve months", "the latest 4 quarterly periods"),
    ("margins TTM", "the latest 4 quarterly periods"),
    ("margins over the last few quarters", "the latest 4 quarterly periods"),
    ("margins over the past 2 years", "the latest 8 quarterly periods"),
    ("margins year-over-year", "the latest 4 quarterly periods"),
    ("margins sequentially", "the latest 2 quarterly periods"),
    ("margins recently", "the latest 4 quarterly periods"),
    ("margins in the last two weeks", "the latest filing"),
    ("margins this year", "this fiscal year"),
    ("margins last year", "last fiscal year"),
    ("margins a year ago", "the same period a year earlier"),
    ("margins year to date", "year to date (the latest fiscal year)"),
    ("margins YTD", "year to date (the latest fiscal year)"),
    ("What do they expect for next year?", "the future (outlook statements in the latest filings)"),
    ("How did Q4 go?", "the latest fiscal Q4"),
    ("margins in the third quarter", "the latest fiscal Q3"),
    ("compare 2022 and 2024", "fiscal 2022 and fiscal 2024"),           # both years, not 2022-2024
    ("Q3 FY24 vs fiscal 2025", "Q3 fiscal 2024 and fiscal 2025"),      # quarter kept, not widened
])
def test_parse(q, want):
    p = parse_time(q)
    assert " and ".join(r.describe() for r in p.refs) == want


@pytest.mark.parametrize("q", [
    "How much is capex?", "spent $2,022 million", "grew 2022%", "revenue of 2022.5 million",
    "a 2022,500 unit order", "What may affect margins?", "What did they say about after-tax income?",
    "What are the risks of the March Madness sponsorship?", "Do a few customers account for most sales?",
    "What did they say about the 53-week year?",
])
def test_not_a_time_phrase(q):
    p = parse_time(q)
    assert not p.refs and not p.event


@pytest.mark.parametrize("q, event", [
    ("margins before the pandemic", "before the pandemic"),
    ("margins since the OpenAI deal", "since the OpenAI deal"),
    ("margins post-pandemic", "post-pandemic"),
])
def test_events_are_flagged_not_guessed(q, event):
    p = parse_time(q)
    assert not p.refs and p.event == event and p.spread


def test_time_words_leave_the_search():
    for q in ["gross margin in the six months ended March 31, 2025",
              "gross margin over the trailing twelve months",
              "gross margin in the holiday quarter of 2024",
              "gross margin a year ago"]:
        words = set(rag.expand_query(q))
        assert {"gross", "margin"} <= words
        assert not words & {"month", "ended", "march", "trailing", "twelve", "holiday", "quarter", "year", "ago"}, q


def test_events_keep_the_event_word_as_topic():
    words = set(rag.expand_query("What did they say about margins since the OpenAI deal?"))
    assert {"openai", "deal"} <= words and "since" not in words


def test_count_next_to_period_spreads_within_it():
    """"over a few quarters in fiscal 2025": the period picks filings, the count only spreads."""
    p = parse_time("How did margins change over a few quarters in fiscal 2025?")
    assert [r.describe() for r in p.refs] == ["fiscal 2025"] and p.spread
    assert _win("How did margins change over a few quarters in fiscal 2025?") == \
        ["2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30"]


# ---- calendars -----------------------------------------------------------------------------------

@pytest.mark.parametrize("date, end_month, want", [
    ("2024-06-30", 6, (2024, 4)), ("2024-09-30", 6, (2025, 1)), ("2023-03-31", 6, (2023, 3)),
    ("2022-09-24", 9, (2022, 4)), ("2022-10-01", 9, (2022, 4)), ("2022-12-31", 9, (2023, 1)),
    ("2023-01-31", 1, (2023, 4)), ("2022-04-30", 1, (2023, 1)),
    ("2022-12-31", 12, (2022, 4)), ("2023-01-01", 12, (2022, 4)),
])
def test_fiscal_label(date, end_month, want):
    assert fiscal_label(date, end_month) == want


@pytest.mark.parametrize("date, want", [
    ("2025-03-29", "2025-03-31"), ("2022-10-01", "2022-09-30"), ("2024-12-31", "2024-12-31"),
    ("2023-01-01", "2022-12-31"),
])
def test_nominal_end(date, want):
    assert f"{nominal_end(date):%Y-%m-%d}" == want


# ---- resolving windows per company ---------------------------------------------------------------

@pytest.mark.parametrize("q, ticker, want", [
    # named fiscal periods, each company's own year
    ("margins in fiscal 2025", "MSFT", ["2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30"]),
    ("margins in fiscal 2025", "AAPL", ["2024-12-28", "2025-03-29", "2025-06-28", "2025-09-27"]),
    ("margins in fiscal 2025", "WMT", ["2024-04-30", "2024-07-31", "2024-10-31", "2025-01-31"]),
    ("margins in H1 fiscal 2025", "MSFT", ["2024-09-30", "2024-12-31"]),
    ("margins before fiscal 2025", "MSFT", ["2024-06-30"]),
    ("margins after fiscal 2024", "AAPL", ["2024-12-28", "2025-03-29", "2025-06-28", "2025-09-27"]),
    # calendar dates are calendar dates: December 2024 is Microsoft's fiscal 2025 Q2
    ("margins as of December 31, 2024", "MSFT", ["2024-12-31"]),
    ("margins in the quarter containing December 31, 2024", "MSFT", ["2024-12-31"]),
    ("margins on December 31, 2024", "AAPL", ["2024-12-28"]),
    ("margins on December 31, 2024", "WMT", ["2025-01-31"]),      # Walmart's Nov-Jan quarter
    ("margins in March 2025", "AAPL", ["2025-03-29"]),
    ("margins as of March 31, 2025", "WMT", ["2025-01-31"]),      # latest period ending by then
    ("margins in the six months ended March 31, 2025", "MSFT", ["2024-12-31", "2025-03-31"]),
    ("margins in the six months ended March 29, 2025", "AAPL", ["2024-12-28", "2025-03-29"]),
    ("margins for the fiscal year ended June 30, 2025", "MSFT",
     ["2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30"]),
    ("margins since March 2025", "MSFT", ["2025-03-31", "2025-06-30", "2025-09-30"]),
    ("margins before April 2025", "AAPL", ["2024-09-28", "2024-12-28", "2025-03-29"]),
    ("margins in the December 2024 quarter", "AAPL", ["2024-12-28"]),
    ("margins in the holiday quarter of 2024", "MSFT", ["2024-12-31"]),
    ("margins in the holiday quarter of 2024", "WMT", ["2025-01-31"]),
    ("margins in the holiday quarter", "AAPL", ["2024-12-28"]),   # latest one before Nov 15, 2025
    # relative, counted back from the anchor (2025-11-15)
    ("margins last quarter", "MSFT", ["2025-09-30"]),
    ("margins last quarter", "AAPL", ["2025-09-27"]),
    ("margins in the latest 10-K", "MSFT", ["2025-06-30"]),
    ("margins over the past 6 months", "MSFT", ["2025-06-30", "2025-09-30"]),
    ("margins over the last few quarters", "MSFT", ["2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30"]),
    ("margins year-over-year", "MSFT", ["2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30"]),
    ("margins this year", "MSFT", ["2025-09-30"]),                # fiscal 2026 has begun
    ("margins last year", "MSFT", ["2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30"]),
    ("margins a year ago", "MSFT", ["2024-09-30"]),
    ("margins year to date", "MSFT", ["2025-09-30"]),
    ("How did Q4 go?", "MSFT", ["2025-06-30"]),
    ("margins in the third quarter", "MSFT", ["2025-03-31"]),
    ("margins in March", "MSFT", ["2025-03-31"]),
])
def test_window(q, ticker, want):
    assert _win(q, ticker) == want


def test_future_period_uses_latest_filings_and_says_so():
    pf = resolve(_corpus(), "What do they expect for margins in fiscal 2027?", ANCHOR)
    assert pf.matched and _ends(pf, "MSFT") == ["2025-06-30", "2025-09-30"]
    assert "isn't covered by the loaded filings yet" in pf.note
    pf = resolve(_corpus(), "margins this year", ANCHOR)   # Apple's fiscal 2026 has no filing yet
    assert _ends(pf, "AAPL") == ["2025-09-27"] and "AAPL" in pf.note


def test_missing_past_period_warns():
    pf = resolve(_corpus(), "margins in fiscal 2019", ANCHOR)
    assert not pf.matched and "No loaded filing covers fiscal 2019" in pf.note
    assert qa.period_banner(pf).startswith("**Warning:")


def test_period_after_a_companys_latest_filing_is_said_per_company():
    """Walmart's latest loaded filing ends January 2025, so March 2025 is beyond its data: its
    latest filings are searched instead, and the note names Walmart. The others match normally."""
    pf = resolve(_corpus(), "margins in March 2025", ANCHOR)
    assert pf.matched and _ends(pf, "MSFT") == ["2025-03-31"] and _ends(pf, "WMT") == ["2025-01-31"]
    assert "yet for WMT" in pf.note


def test_partly_missing_past_period_says_which_company():
    chunks = [Chunk(f"{t}{d}", t, "10-K", pd.Timestamp(d), "mdna", "Gross margin was stable.", f"{t}{d}")
              for t, d in [("MSFT", "2024-06-30"), ("MSFT", "2025-06-30"), ("WMT", "2025-01-31")]]
    pf = resolve(chunks, "margins in fiscal 2024", ANCHOR)      # Walmart's fiscal 2024 isn't loaded
    assert pf.matched and [c.id for c in pf.kept] == ["MSFT2024-06-30"]
    assert "No WMT filing covers fiscal 2024" in pf.note


# ---- defaults ------------------------------------------------------------------------------------

def test_default_is_latest_annual_and_later():
    pf = resolve(_corpus(), "What are their main risks?", ANCHOR)
    assert pf.source == "default" and not pf.spread
    assert _ends(pf, "MSFT") == ["2025-06-30", "2025-09-30"]
    assert _ends(pf, "AAPL") == ["2025-09-27"]
    assert _ends(pf, "WMT") == ["2025-01-31"]


def test_change_question_without_span_searches_everything():
    pf = resolve(_corpus(), "How has gross margin changed?", ANCHOR, temporal=True)
    assert pf.source == "all" and pf.spread and len(pf.kept) == len(FILINGS)
    assert "gives no span" in pf.note


def test_event_searches_everything_and_says_why():
    pf = resolve(_corpus(), "margins since the OpenAI deal", ANCHOR)
    assert pf.source == "event" and len(pf.kept) == len(FILINGS) and "can't date" in pf.note


def test_deleted_paragraph_is_not_presented_as_current():
    """Regression: a current-state question used to search every filing, so a risk the company
    deleted after fiscal 2024 still came back as if it were current."""
    old = Chunk("old:rf:0", "MSFT", "10-K", pd.Timestamp("2024-06-30"), "risk_factors",
                "Our cryptocurrency holdings expose us to price volatility.", _accn("MSFT", "10-K", "2024-06-30"))
    chunks = [c for c in _corpus([old]) if c.ticker == "MSFT"]
    r = rag.Retriever(chunks, anchor=ANCHOR)
    assert "old:rf:0" in [c.id for c, _ in r.search("What risks do they mention about cryptocurrency?",
                                                     period_filter=False)]
    hits, pf = r.search_with_period("What risks do they mention about cryptocurrency?")
    assert pf.source == "default" and "old:rf:0" not in [c.id for c, _ in hits]
    hits, _ = r.search_with_period("What risks did they mention about cryptocurrency in fiscal 2024?")
    assert [c.id for c, _ in hits] == ["old:rf:0"]


def test_year_question_gets_that_years_passage():
    """Regression from v24: identical paragraphs across years, digits not indexed."""
    chunks = [Chunk(f"m{d}", "MSFT", "10-K", pd.Timestamp(d), "mdna",
                    f"Gross margin percentage decreased to {p}% driven by AI infrastructure.", f"m{d}")
              for d, p in [("2022-06-30", 69), ("2023-06-30", 67), ("2024-06-30", 66)]]
    hits, pf = rag.Retriever(chunks, anchor=ANCHOR).search_with_period("gross margin in 2022?")
    assert pf.matched and [c.id for c, _ in hits] == ["m2022-06-30"]


def test_no_10k_falls_back_to_calendar_with_caveat():
    chunks = [Chunk(f"q{d}", "NEW", "10-Q", pd.Timestamp(d), "mdna", "Gross margin was stable.", f"q{d}")
              for d in ("2022-03-31", "2023-03-31")]
    pf = resolve(chunks, "gross margin in 2022", ANCHOR)
    assert [c.id for c in pf.kept] == ["q2022-03-31"] and "unknown" in pf.note


# ---- answers -------------------------------------------------------------------------------------

def test_banner_states_the_window_every_time():
    assert qa.period_banner(resolve(_corpus(), "main risks?", ANCHOR)).startswith(
        "_Time window (default): the latest annual report and the quarterly reports after it.")
    assert qa.period_banner(resolve(_corpus(), "margins last quarter", ANCHOR)).startswith(
        "_Time window: the latest filing. AAPL: 1 filing, period ending 2025-09-27; MSFT: 1 filing")


def test_answer_shows_warning_and_tells_model():
    class LLM:
        def call_text(self, system, prompt):
            self.prompt = prompt
            return "The excerpts are from fiscal 2025, not 2019 [R1]."
    llm = LLM()
    ans = qa.answer_from_chunks([c for c in _corpus() if c.ticker == "MSFT"],
                                "What did they say about gross margin in fiscal 2019?", llm, anchor=ANCHOR)
    first, second = ans.text.split("\n\n")[:2]
    assert first.startswith("_I understood: MSFT") and second.startswith("**Warning: No loaded filing covers fiscal 2019")
    assert "PERIOD NOTE:" in llm.prompt


# ---- earlier fixes: time-phrase pattern, stemming, question words ------------------------------

@pytest.mark.parametrize("q, word", [
    ("How exposed are they to foreign exchange rates?", "exchange"),
    ("What did the Securities and Exchange Commission say?", "exchange"),
    ("What are the terms of the revolving credit facility?", "revolving"),
])
def test_stems_no_longer_match_inside_words(q, word):
    assert not rag.is_temporal(q) and word in rag.expand_query(q)


def test_question_words_checked_before_stemming():
    assert "doe" not in rag.expand_query("What does Microsoft say about capex?")


def test_news_and_goods_keep_their_s():
    assert rag.stem("news") == "news" and rag.stem("goods") == "goods" and rag.stem("risks") == "risk"
    assert "new" not in rag.expand_query("What did they say about news advertising?")


def test_few_is_still_a_topic_word_outside_a_time_phrase():
    q = "Do a few customers account for most of the sales?"
    assert not rag.is_temporal(q) and "few" in rag.expand_query(q)


def test_financial_tool_compares_new_york_dates():
    """The as-of cutoff is 11 pm New York, already the next day in UTC. Filing dates must be
    compared with the New York date, or figures filed the day after the as-of date get in."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from copilot.analysis.agent_tools import Context
    ctx = Context(None, datetime(2025, 7, 30, 23, 0, tzinfo=ZoneInfo("America/New_York")))
    assert str(ctx.when_date_et) == "2025-07-30" and str(ctx.when_utc.date()) == "2025-07-31"
