"""Time windows: which filings a question is about.

Every question gets a time window, stated above the answer:

  * a period it names ("fiscal 2025", "Q3 FY24", "March 31, 2025", "H1 2024", "the 2010s")
  * a relative phrase, counted back from the as-of date ("last quarter", "past 6 months",
    "a year ago", "year to date", "over the last few quarters")
  * nothing at all: questions about the current state get the latest annual report plus the
    quarterly reports after it, so a paragraph a company has since deleted can't be presented
    as current; questions about change ("how has X changed") get every loaded filing
  * an event ("since the pandemic"): it can't be dated by rules, so every filing is searched and
    the answer says the period should be given as a date

Filings are the unit: the finest period that can be answered is the quarter of one 10-Q. Months,
dates and weeks therefore map to the quarter containing them, and the banner says so.

Each company's fiscal calendar is inferred from its own 10-K dates (Apple: September, Microsoft:
June, Walmart: January). Fiscal year N is the year that ENDS in calendar year N. Calendar dates
("December 31, 2024") are always calendar dates: for Microsoft that quarter is Q2 of fiscal 2025.

How the text is read: a list of patterns, most specific first. Each match claims its characters,
so a later, smaller pattern can't reuse them ("Q3 FY24" is one quarter, not also the year
"FY24"). The claimed text is removed from the search words (strip_period).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

# 52/53-week years end near month end, sometimes a few days into the next month (Disney's fiscal
# 2022 ended October 1). Dates are shifted back this many days before their month is read.
_SLACK_DAYS = 10
ANNUAL_FORMS = ("10-K", "10-K/A", "20-F", "40-F")
_QUARTER_MAX_DAYS = 100     # a filing "contains" a date only if its period ends within this


# ---- calendar helpers ----------------------------------------------------------------------------

def nominal_end(report_date) -> pd.Timestamp:
    """The month-end a period end stands for: Apple's 2025-03-29 and Disney's 2022-10-01 become
    2025-03-31 and 2022-09-30. All date comparisons use this."""
    d = pd.Timestamp(report_date) - pd.Timedelta(days=_SLACK_DAYS)
    return (d + pd.offsets.MonthEnd(0)).normalize()


def fiscal_label(report_date, fy_end_month: int, ticker: str | None = None) -> tuple[int, int]:
    """(fiscal year, fiscal quarter 1-4) of a filing period ending on `report_date`. Fiscal year N
    is the one ending in calendar year N, except for companies that name it by the year it starts
    (fiscal_conventions.json: Target's fiscal 2024 ended February 1, 2025)."""
    d = pd.Timestamp(report_date) - pd.Timedelta(days=_SLACK_DAYS)
    fy = d.year if d.month <= fy_end_month else d.year + 1
    if ticker and ticker.upper() in START_YEAR_NAMING:
        fy -= 1
    return fy, (d.month - fy_end_month - 1) % 12 // 3 + 1


def _load_conventions() -> frozenset:
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "fiscal_conventions.json"
    raw = json.loads(path.read_text()) if path.exists() else {}
    return frozenset(t.upper() for t, v in raw.items() if not t.startswith("_") and v == "start")


START_YEAR_NAMING = _load_conventions()


def fiscal_year_end_months(chunks) -> dict[str, int | None]:
    """{ticker: month its fiscal year ends}, from its 10-K period dates; None without a 10-K."""
    months: dict[str, Counter] = {}
    for c in chunks:
        months.setdefault(c.ticker, Counter())
        if c.form in ANNUAL_FORMS:
            months[c.ticker][(pd.Timestamp(c.report_date) - pd.Timedelta(days=_SLACK_DAYS)).month] += 1
    return {t: (cnt.most_common(1)[0][0] if cnt else None) for t, cnt in months.items()}


# ---- time references -----------------------------------------------------------------------------

@dataclass(frozen=True)
class TimeRef:
    """One time reference found in a question. `kind` decides which fields matter:
      fiscal      years first..last (None = open), optional quarters, calendar or fiscal
      range       nominal period ends from start to end; end_contains adds the quarter holding `end`
      contains    the quarter containing `date` (or `month` of the latest year before the anchor)
      asof        the latest period ending on or before `date`
      ending      periods ending in the `n` months up to `date` ("six months ended March 31, 2025")
      month_q     the quarter ending in `month` of `year` (None: the latest one)
      holiday     the fiscal quarter containing December 25 of `year` (None: the latest one)
      latest      the `n` most recent filings (optionally only annual or quarterly ones)
      latest_q    the most recent fiscal quarter number quarters[0]
      fiscal_rel  the fiscal year containing the anchor, plus `offset` (0 this year, -1 last year)
      ytd         the fiscal year of the latest filing
      year_ago    the filing about one year before the latest one
      forward     the future: the latest filings, where outlook statements are
    """
    kind: str
    text: str = ""
    first: int | None = None
    last: int | None = None
    quarters: tuple[int, ...] | None = None
    calendar: bool = False
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    end_contains: bool = False
    date: pd.Timestamp | None = None
    month: int | None = None
    year: int | None = None
    n: int | None = None
    offset: int = 0
    form: str | None = None          # "annual" / "quarterly" for kind="latest"
    spread: bool = False             # results should come from several filings
    note: str = ""

    @property
    def relative(self) -> bool:
        return self.kind in ("latest", "latest_q", "fiscal_rel", "ytd", "year_ago", "forward")

    def describe(self) -> str:
        k, cal = self.kind, ("calendar" if self.calendar else "fiscal")
        if k == "fiscal":
            if self.first is None:
                yrs = f"{cal} {self.last} and earlier"
            elif self.last is None:
                yrs = f"{cal} {self.first} onward"
            else:
                yrs = f"{cal} {self.first}" + (f"-{self.last}" if self.last != self.first else "")
            if self.quarters == (1, 2):
                return f"H1 {yrs}"
            if self.quarters == (3, 4):
                return f"H2 {yrs}"
            if self.quarters and len(self.quarters) > 1:
                qs = self.quarters
                run = list(qs) == list(range(qs[0], qs[-1] + 1))
                return (f"Q{qs[0]}-Q{qs[-1]} {yrs}" if run else ", ".join(f"Q{q}" for q in qs) + f" {yrs}")
            return f"Q{self.quarters[0]} {yrs}" if self.quarters else yrs
        if k == "qspan":
            a, b = self.quarters
            return f"Q{a} {cal} {self.first} to Q{b} {cal} {self.last}"
        if k == "range":
            a = f"{self.start:%Y-%m-%d}" if self.start is not None else None
            b = f"{self.end:%Y-%m-%d}" if self.end is not None else None
            if a and b:
                return f"periods from {a} through {b}"
            return f"periods from {a} onward" if a else f"periods through {b}"
        if k == "contains":
            when = f"{self.date:%Y-%m-%d}" if self.date is not None else f"the latest {_MONTH_NAMES[self.month]}"
            return f"the quarter containing {when}"
        if k == "asof":
            return f"the latest period ending by {self.date:%Y-%m-%d}"
        if k == "ending":
            return f"the {self.n} months ended {self.date:%Y-%m-%d}"
        if k == "month_q":
            return f"the {_MONTH_NAMES[self.month]} {self.year or ''} quarter".replace("  ", " ")
        if k == "holiday":
            return f"the holiday quarter{f' of {self.year}' if self.year else ''} (the fiscal quarter containing December 25)"
        if k == "latest":
            what = {"annual": "annual report", "quarterly": "quarterly report",
                    "call": "earnings call"}.get(self.form, "filing")
            return f"the latest {what}" if self.n == 1 else f"the latest {self.n} quarterly periods"
        if k == "latest_q":
            return f"the latest fiscal Q{self.quarters[0]}"
        if k == "fiscal_rel":
            return {0: "this fiscal year", -1: "last fiscal year"}.get(self.offset, f"fiscal year {self.offset:+d}")
        if k == "ytd":
            return "year to date (the latest fiscal year)"
        if k == "year_ago":
            return "the same period a year earlier"
        if k == "forward":
            return "the future (outlook statements in the latest filings)"
        return k


# ---- the patterns --------------------------------------------------------------------------------

_MONTH_NAMES = {i: m for i, m in enumerate(
    ["", "January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"])}
_MONTH_NUM = {m[:3].lower(): i for i, m in _MONTH_NAMES.items() if m}
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
              "couple": 2, "couple of": 2, "few": 4, "several": 6}
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}

# A year 2000-2099 that isn't part of a number ("$2,022", "2022.5", "2022%", "2022,500") or a
# word ("2020s"). A comma is fine when no digit follows: "In 2022, margins ..." is a year.
_Y4 = r"(?<![\d$,.])(20\d{2})(?!\d|%|\.\d|,\d|[a-z])"
_Y4N = r"(?<![\d$,.])20\d{2}(?!\d|%|\.\d|,\d|[a-z])"
_FYTAG = r"(?:fiscal(?: year)?|fy)"
_CAL = r"(calendar(?: year)?|cy)"
_YY = r"(?:20)?\d{2}"
_MON = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
        r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?![a-z])\.?")
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_DATE_DAY = (rf"(?:\b{_MON}\s+{_DAY},?\s+{_Y4N}|\b{_DAY}\s+{_MON},?\s+{_Y4N}"
             r"|(?<![\d$,.])20\d{2}-\d{1,2}-\d{1,2}(?!\d)|(?<![\d/])\d{1,2}/\d{1,2}/(?:20)?\d{2}(?![\d/]))")
_DATE_MONTH = rf"(?:\b{_MON}\s+(?:of\s+)?{_Y4N})"
_DATE = rf"(?:{_DATE_DAY}|{_DATE_MONTH})"
_NUMW = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"


def _year(tok: str) -> int:
    y = int(tok)
    return y + 2000 if y < 100 else y


def parse_date(s: str) -> tuple[pd.Timestamp, str]:
    """(date, 'day' or 'month') from text matched by _DATE. Month-only dates get day 1."""
    s = s.strip().lower().replace(",", " ").replace(".", " ")
    if m := re.fullmatch(r"(20\d{2})-(\d{1,2})-(\d{1,2})", s.replace(" ", "")):
        return pd.Timestamp(int(m[1]), int(m[2]), int(m[3])), "day"
    if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", s.replace(" ", "")):
        return pd.Timestamp(_year(m[3]), int(m[1]), int(m[2])), "day"
    words = s.split()
    mon = next(_MONTH_NUM[w[:3]] for w in words if w[:3] in _MONTH_NUM and not w[0].isdigit())
    year = next(int(w) for w in words if re.fullmatch(r"20\d{2}", w))
    days = [int(re.match(r"\d+", w)[0]) for w in words if re.match(r"\d{1,2}(st|nd|rd|th)?$", w)]
    return (pd.Timestamp(year, mon, days[0]), "day") if days else (pd.Timestamp(year, mon, 1), "month")


def _start_of(s: str) -> pd.Timestamp:
    return parse_date(s)[0]


def _end_of(s: str) -> pd.Timestamp:
    d, prec = parse_date(s)
    return (d + pd.offsets.MonthEnd(0)).normalize() if prec == "month" else d


def _cal(g) -> bool:
    return bool(g)


# Each handler gets the match and returns a list of TimeRefs, or None to leave the text unclaimed.
def _h_between_dates(m):
    return [TimeRef("range", m[0], start=_start_of(m[1]), end=_end_of(m[2]), end_contains=True, spread=True)]


def _h_asof(m):
    return [TimeRef("asof", m[0], date=_end_of(m[1]))]


def _h_ending(m):
    unit = m[1].lower()
    n = 12 if "year" in unit else 3 if "quarter" in unit else _NUM_WORDS.get(unit, None) or int(unit)
    return [TimeRef("ending", m[0], date=_end_of(m[2]), n=n, spread=n > 3)]


def _h_week_of(m):
    return [TimeRef("contains", m[0], date=_start_of(m[1]),
                    note="Filings don't report weekly; this is the quarter containing that week.")]


def _h_since_date(m):
    word = m[1].lower()
    start = _start_of(m[2]) if word in ("since", "from") else _end_of(m[2]) + pd.Timedelta(days=1)
    return [TimeRef("range", m[0], start=start, spread=True)]


def _h_before_date(m):
    word = m[1].lower()
    if word in ("before", "prior to"):
        return [TimeRef("range", m[0], end=_start_of(m[2]) - pd.Timedelta(days=1), spread=True)]
    return [TimeRef("range", m[0], end=_end_of(m[2]), end_contains=True, spread=True)]


def _h_month_quarter_year(m):
    d, _ = parse_date(m[1])
    return [TimeRef("month_q", m[0], month=d.month, year=d.year)]


def _h_date(m):
    d, prec = parse_date(m[0])
    return [TimeRef("contains", m[0], date=d if prec == "day" else d + pd.Timedelta(days=14))]


def _h_decade(m):
    base = int(m[2]) * 10
    a, b = {"early": (0, 3), "mid": (4, 6), "late": (7, 9)}.get((m[1] or "").lower(), (0, 9))
    return [TimeRef("fiscal", m[0], first=base + a, last=base + b, spread=True)]


def _h_range(m):
    a, b = _year(m[2]), _year(m[3])
    return None if b < a else [TimeRef("fiscal", m[0], first=a, last=b, calendar=_cal(m[1]), spread=True)]


def _h_since(m):
    return [TimeRef("fiscal", m[0], first=_year(m[2]), calendar=_cal(m[1]), spread=True)]


def _h_before_year(m):
    word, y = m[1].lower().rstrip("-").strip(), _year(m[3])
    if word in ("before", "prior to", "pre"):
        return [TimeRef("fiscal", m[0], last=y - 1, calendar=_cal(m[2]), spread=True)]
    if word in ("after", "post"):
        return [TimeRef("fiscal", m[0], first=y + 1, calendar=_cal(m[2]), spread=True)]
    return [TimeRef("fiscal", m[0], last=y, calendar=_cal(m[2]), spread=True)]   # until / through / up to


def _h_half(m):
    h = int(m[1] or m[2])
    y = _year(m[4])
    return [TimeRef("fiscal", m[0], first=y, last=y, quarters=(1, 2) if h == 1 else (3, 4),
                    calendar=_cal(m[3]), spread=True)]


def _h_half_word(m):
    y = _year(m[3])
    return [TimeRef("fiscal", m[0], first=y, last=y, quarters=(1, 2) if m[1].lower() == "first" else (3, 4),
                    calendar=_cal(m[2]), spread=True)]


def _h_quarter(m):          # groups: quarter, calendar, year
    y = _year(m[3])
    return [TimeRef("fiscal", m[0], first=y, last=y, quarters=(int(m[1]),), calendar=_cal(m[2]))]


def _h_quarter_yf(m):       # groups: cy, year, quarter
    y = _year(m[2])
    return [TimeRef("fiscal", m[0], first=y, last=y, quarters=(int(m[3]),), calendar=_cal(m[1]))]


def _h_quarter_word(m):     # groups: ordinal or last/final, calendar, year
    y, q = _year(m[3]), _ORD.get(m[1].lower(), 4)
    return [TimeRef("fiscal", m[0], first=y, last=y, quarters=(q,), calendar=_cal(m[2]))]


_QWORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4,
          "two": 2, "three": 3, "2": 2, "3": 3}


def _h_qspan(m):            # groups: q1, y1, q2, y2 -> "Q4 2024 to Q2 2025"
    q1, y1, q2, y2 = int(m[1]), _year(m[2]), int(m[3]), _year(m[4])
    if (y2, q2) < (y1, q1):
        return None
    if y1 == y2:
        return [TimeRef("fiscal", m[0], first=y1, last=y1, quarters=tuple(range(q1, q2 + 1)), spread=True)]
    return [TimeRef("qspan", m[0], first=y1, last=y2, quarters=(q1, q2), spread=True)]


def _h_qrange(m):           # groups: q1, sep, q2, cal, year -> "Q1 to Q3 fiscal 2025"
    q1, q2, y = int(m[1]), int(m[3]), _year(m[5])
    if q2 < q1:
        return None
    qs = tuple(range(q1, q2 + 1)) if m[2].lower() not in ("and", "&") else (q1, q2)
    return [TimeRef("fiscal", m[0], first=y, last=y, quarters=qs, calendar=_cal(m[4]), spread=len(qs) > 1)]


def _h_qlist(m):            # groups: the list, cal, year -> "Q1, Q2 and Q3 of 2025"
    qs = tuple(sorted({int(x) for x in re.findall(r"[1-4]", m[1])}))
    y = _year(m[3])
    return [TimeRef("fiscal", m[0], first=y, last=y, quarters=qs, calendar=_cal(m[2]), spread=len(qs) > 1)]


def _h_qwords(m):           # groups: first|last, count, cal, year -> "the first three quarters of 2025"
    n, y = _QWORD[m[2].lower()], _year(m[4])
    qs = tuple(range(1, n + 1)) if m[1].lower() == "first" else tuple(range(5 - n, 5))
    return [TimeRef("fiscal", m[0], first=y, last=y, quarters=qs, calendar=_cal(m[3]), spread=True)]


def _h_qordinals(m):        # groups: ord1, sep, ord2, cal, year -> "the second and third quarters of 2025"
    a, b, y = _ORD[m[1].lower()], _ORD[m[3].lower()], _year(m[5])
    if b < a:
        return None
    qs = (a, b) if m[2].lower() in ("and", "&") else tuple(range(a, b + 1))
    return [TimeRef("fiscal", m[0], first=y, last=y, quarters=qs, calendar=_cal(m[4]), spread=True)]


def _h_holiday(m):
    y = m[1] or m[2]
    return [TimeRef("holiday", m[0], year=int(y) if y else None)]


def _h_month_quarter(m):
    return [TimeRef("month_q", m[0], month=_MONTH_NUM[m[1][:3].lower()])]


def _h_year(m):
    y = _year(m[2])
    return [TimeRef("fiscal", m[0], first=y, last=y, calendar=_cal(m[1]))]


def _h_last_n(m):
    count, unit = m[1].lower(), m[2].lower()
    n = _NUM_WORDS.get(count) or int(count)
    if unit.startswith("week"):
        return [TimeRef("latest", m[0], n=1, note="Filings don't report weekly; this is the latest filing.")]
    quarters = n * 4 if unit.startswith("year") else math.ceil(n / 3) if unit.startswith("month") else n
    return [TimeRef("latest", m[0], n=max(1, quarters), spread=quarters > 1)]


def _latest(n, spread=None, **kw):
    return lambda m: [TimeRef("latest", m[0], n=n, spread=(n > 1) if spread is None else spread, **kw)]


def _kind(kind, **kw):
    return lambda m: [TimeRef(kind, m[0], **kw)]


def _h_latest_form(m):
    w = m[1].lower()
    form = ("annual" if ("10-k" in w or "annual" in w) else "quarterly" if ("10-q" in w or "quarterly" in w)
            else "call" if ("call" in w or "transcript" in w) else None)
    return [TimeRef("latest", m[0], n=1, form=form)]


def _h_latest_q(m):
    return [TimeRef("latest_q", m[0], quarters=(int(m[1]) if m[1].isdigit() else _ORD[m[1].lower()],))]


def _h_month_alone(m):
    if m[2][:3].lower() == "may" and not m[2].startswith("May"):
        return None        # "may" in lower case is the verb
    return [TimeRef("contains", m[0], month=_MONTH_NUM[m[2][:3].lower()])]


_P = lambda rx: re.compile(rx, re.I)  # noqa: E731
_QSEP = r"(-|–|to|through|thru|and|&)"
_PATTERNS: list[tuple[str, re.Pattern, object]] = [
    # -- quarter ranges and lists, with the year applying to all of them ------------------------
    ("qspan", _P(rf"\b(?:from\s+|between\s+)?q([1-4])\s*(?:of\s+)?(?:{_FYTAG}\s*)?'?({_YY})\s*(?:-|–|to|through|thru|and)"
                 rf"\s*q([1-4])\s*(?:of\s+)?(?:{_FYTAG}\s*)?'?({_YY})\b"), _h_qspan),
    ("qlist", _P(rf"\b(q[1-4](?:\s*(?:,|,?\s*and|&)\s*q[1-4])+)\s*(?:of\s+)?(?:the\s+)?(?:{_CAL}\s*|{_FYTAG}\s*)?'?({_YY})\b"),
     lambda m: None if re.match(r"between", m.string[max(0, m.start() - 8):m.start()].strip(), re.I) else _h_qlist(m)),
    ("qrange", _P(rf"\bbetween\s+q([1-4])\s*(and|&)\s*q([1-4])\s*(?:of\s+)?(?:the\s+)?"
                  rf"(?:{_CAL}\s*|{_FYTAG}\s*)?'?({_YY})\b"),
     lambda m: _h_qrange(type("M", (), {"__getitem__": lambda s, i: [m[0], m[1], "to", m[3], m[4], m[5]][i]})())),
    ("qrange", _P(rf"\b(?:from\s+)?q([1-4])\s*(-|–|to|through|thru)\s*q([1-4])\s*(?:of\s+)?(?:the\s+)?"
                  rf"(?:{_CAL}\s*|{_FYTAG}\s*)?'?({_YY})\b"), _h_qrange),
    ("qwords", _P(rf"\b(?:the\s+)?(first|last|final)\s+(two|three|2|3)\s+(?:fiscal\s+)?quarters\s+(?:of\s+)?(?:the\s+)?"
                  rf"(?:{_CAL}\s*|{_FYTAG}\s*)?'?{_Y4}"), _h_qwords),
    ("qwords", _P(rf"\b(?:the\s+)?(first|second|third|fourth|1st|2nd|3rd|4th)\s+(and|&|through|to)\s+"
                  rf"(first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:fiscal\s+)?quarters\s+(?:of\s+)?(?:the\s+)?"
                  rf"(?:{_CAL}\s*|{_FYTAG}\s*)?'?{_Y4}"), _h_qordinals),
    # -- full dates and months, with the words around them ------------------------------------
    ("dates", _P(rf"\b(?:between|from)\s+({_DATE})\s+(?:and|to|through|until)\s+({_DATE})"), _h_between_dates),
    ("dates", _P(rf"\bas\s+of\s+(?:the\s+end\s+of\s+)?({_DATE})"), _h_asof),
    ("dates", _P(rf"\b(three|six|nine|twelve|\d{{1,2}}|(?:fiscal\s+)?year|quarter)[- ]?(?:months?\s+)?"
                 rf"(?:ended|ending)\s+(?:on\s+)?({_DATE})"), _h_ending),
    ("dates", _P(rf"\bweek\s+(?:of|ended|ending)\s+({_DATE_DAY})"), _h_week_of),
    ("dates", _P(rf"\b(since|after|from)\s+({_DATE})"), _h_since_date),
    ("dates", _P(rf"\b(before|prior to|until|through|up to|by)\s+({_DATE})"), _h_before_date),
    ("dates", _P(rf"\b(?:the\s+)?({_DATE_MONTH})\s+quarter\b"), _h_month_quarter_year),
    ("dates", _P(_DATE), _h_date),
    # -- decades and year spans -----------------------------------------------------------------
    ("decade", _P(r"\b(?:the\s+)?(?:(early|mid|late)[- ])?(20\d)0s\b"), _h_decade),
    ("range", _P(rf"\b(?:between|from)\s+(?:{_CAL}\s*|{_FYTAG}\s*'?)?{_Y4}"
                 rf"\s+(?:and|to|through|until)\s+(?:{_FYTAG}\s*'?)?{_Y4}"), _h_range),
    ("range", _P(rf"(?:\b{_CAL}\s*|\b{_FYTAG}\s*'?)?{_Y4}\s*(?:-|–|to|through)\s*{_Y4}"), _h_range),
    ("since", _P(rf"\bsince\s+(?:{_CAL}\s*|{_FYTAG}\s*)'?({_YY})\b"), _h_since),
    ("since", _P(rf"\bsince\s+(){_Y4}"), _h_since),
    ("before", _P(rf"\b(before|prior to|pre-|until|through|up to|after|post-)\s*(?:{_CAL}\s*|{_FYTAG}\s*)'?({_YY})\b"), _h_before_year),
    ("before", _P(rf"\b(before|prior to|pre-|until|through|up to|after|post-)\s*(){_Y4}"), _h_before_year),
    # -- halves and quarters --------------------------------------------------------------------
    ("half", _P(rf"\b(?:h([12])|([12])h)\s*(?:of\s+)?(?:{_CAL}\s*|{_FYTAG}\s*)?'?({_YY})\b"), _h_half),
    ("half", _P(rf"\b(first|second)\s+half\s+(?:of\s+)?(?:the\s+)?(?:{_CAL}\s*|{_FYTAG}\s*)?'?{_Y4}"), _h_half_word),
    ("quarter", _P(rf"\b(?:{_FYTAG}\s*)?q([1-4])\s*(?:of\s+)?(?:{_CAL}\s*|{_FYTAG}\s*)?'?({_YY})\b"), _h_quarter),
    ("quarter", _P(rf"\b(?:(cy)|{_FYTAG})\s*'?({_YY})\s*q([1-4])\b"), _h_quarter_yf),
    ("quarter", _P(rf"\b([1-4])q\s*'?()({_YY})\b"), _h_quarter),
    ("quarter", _P(rf"\b(?:the\s+)?(first|second|third|fourth|1st|2nd|3rd|4th|last|final)\s+(?:fiscal\s+)?quarter"
                   rf"\s+(?:of\s+)?(?:the\s+)?(?:{_CAL}\s*|{_FYTAG}\s*)?'?{_Y4}"), _h_quarter_word),
    ("holiday", _P(rf"\b(?:the\s+)?(?:{_Y4}\s+)?(?:holiday|christmas)(?:\s+shopping)?\s+(?:quarter|season|period)"
                   rf"(?:\s+(?:of\s+)?{_Y4})?"), _h_holiday),
    ("month_q", _P(r"\b(?:the\s+)?(january|february|march|april|may|june|july|august|september|october|november"
                   r"|december)\s+quarter\b"), _h_month_quarter),
    # -- years ----------------------------------------------------------------------------------
    ("year", _P(rf"\b(?:{_CAL}|{_FYTAG})\s*'?({_YY})\b"), _h_year),
    ("year", _P(rf"()\b{_Y4}"), _h_year),
    # -- relative phrases, counted back from the as-of date -------------------------------------
    ("relative", _P(r"\byear[- ](?:over|on)[- ]year\b|\byoy\b|\by/y\b"
                    r"|\b(?:compared?|vs\.?|versus)\s+(?:to\s+|with\s+)?(?:the\s+)?(?:last|prior|previous)\s+year\b"),
     _latest(4)),
    ("relative", _P(r"\bquarter[- ](?:over|on)[- ]quarter\b|\bqoq\b|\bq/q\b|\bsequential(?:ly)?\b"
                    r"|\b(?:compared?|vs\.?|versus)\s+(?:to\s+|with\s+)?(?:the\s+)?(?:last|prior|previous)\s+quarter\b"),
     _latest(2)),
    ("relative", _P(r"\byear[- ]to[- ]date\b|\bytd\b|\bso\s+far\s+this\s+(?:fiscal\s+)?year\b"), _kind("ytd")),
    ("relative", _P(r"\b(?:a\s+year\s+(?:ago|earlier)|year[- ]ago(?:\s+(?:quarter|period))?"
                    r"|(?:the\s+)?same\s+(?:quarter|period)\s+(?:last|a|one)\s+year(?:\s+ago)?"
                    r"|(?:the\s+)?prior[- ]year\s+(?:quarter|period))\b"), _kind("year_ago")),
    ("relative", _P(rf"\b(?:over|in|during|for)?\s*(?:the\s+|a\s+)?(?:last|past|previous|prior|trailing|recent|latest"
                    rf"|most\s+recent)?\s*({_NUMW}|few|several|couple(?:\s+of)?)\s+(?:fiscal\s+)?"
                    rf"(quarters|years|months|weeks)\b"), _h_last_n),
    ("relative", _P(r"\bttm\b|\bltm\b"), _latest(4)),
    ("relative", _P(r"\b(?:over|in|during)?\s*(?:the\s+)?(?:past|trailing)\s+year\b|\bover\s+the\s+(?:last|previous)\s+year\b"),
     _latest(4)),
    ("relative", _P(r"\b(?:the\s+)?(?:last|previous|prior)\s+(?:fiscal\s+)?year\b"), _kind("fiscal_rel", offset=-1)),
    ("relative", _P(r"\b(?:this|the\s+current|current)\s+(?:fiscal\s+)?year\b"), _kind("fiscal_rel", offset=0)),
    ("relative", _P(r"\b(?:next|the\s+coming|the\s+upcoming|upcoming)\s+(?:fiscal\s+)?(?:year|quarter)\b"),
     _kind("forward")),
    ("relative", _P(r"\b(?:the\s+)?(?:latest|most\s+recent|newest|last)\s+(10-k|annual\s+report|annual\s+filing"
                    r"|10-q|quarterly\s+report|quarterly\s+filing|filing|report"
                    r"|(?:earnings\s+|conference\s+)?call|(?:earnings\s+)?(?:call\s+)?transcript)s?\b"), _h_latest_form),
    ("relative", _P(r"\b(?:the\s+)?(?:last|latest|most\s+recent|current|this|past|previous|prior|recent)\s+"
                    r"(?:fiscal\s+)?quarter\b|\bthe\s+quarter\s+just\s+ended\b"), _latest(1)),
    ("relative", _P(r"\bin\s+recent\s+years\b"), _latest(12)),
    ("relative", _P(r"\bin\s+recent\s+quarters\b|\brecently\b|\blately\b|\bof\s+late\b"), _latest(4)),
    ("relative", _P(r"\b(?:this|last|past|previous|recent)\s+weeks?\b"),
     _latest(1, note="Filings don't report weekly; this is the latest filing.")),
    # -- a quarter or month with no year: the latest one ----------------------------------------
    ("latest_q", _P(r"\bq([1-4])\b"), _h_latest_q),
    ("latest_q", _P(r"\b(?:the\s+)?(first|second|third|fourth|1st|2nd|3rd|4th)\s+(?:fiscal\s+)?quarter\b"), _h_latest_q),
    ("month", re.compile(rf"\b(in|during)\s+({_MON})(?!\s*(?:\d|of\s+20))", re.I), _h_month_alone),
]

# Events can't be dated by rules. Only the preposition is removed from the search ("pandemic",
# "OpenAI deal" stay as topic words). Checked only when nothing above matched.
_EVENT_RX = re.compile(r"\b(since|after|before|following|prior to|until)\s+(?:the|their|its|our|a|an)\s+"
                       r"([a-z][\w-]*(?:\s+(?!and\b|or\b|in\b|on\b|of\b|for\b)[a-z][\w-]*){0,3})", re.I)
_EVENT_PREFIX = re.compile(r"\b(pre|post)-(pandemic|covid|merger|acquisition|ipo|spin-?off|split|separation"
                           r"|deal|recession|crisis|launch)\b", re.I)


@dataclass
class ParsedTime:
    refs: list[TimeRef] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)
    event: str = ""                  # the event phrase, if the time was given only as an event

    @property
    def spread(self) -> bool:
        return bool(self.event) or len(self.refs) > 1 or any(r.spread for r in self.refs)


def parse_time(question: str) -> ParsedTime:
    out = ParsedTime()
    taken = [False] * (len(question) + 1)
    for _, rx, handler in _PATTERNS:
        for m in rx.finditer(question):
            if any(taken[m.start():m.end()]):
                continue
            refs = handler(m)
            if not refs:
                continue
            out.refs.extend(refs)
            out.spans.append(m.span())
            for i in range(m.start(), m.end()):
                taken[i] = True
    # A count of quarters next to a named period ("over a few quarters in 2022") describes how to
    # spread results within that period, not a second window: keep the period, keep the spread.
    absolute = [r for r in out.refs if not r.relative]
    if absolute and any(r.kind == "latest" and r.n and r.n > 1 for r in out.refs):
        spread = any(r.spread for r in out.refs)
        out.refs = [r for r in out.refs if not (r.kind == "latest" and r.n and r.n > 1)]
        if spread and len(out.refs) == 1:
            r = out.refs[0]
            out.refs = [TimeRef(**{**r.__dict__, "spread": True})]
    if not out.refs:
        for m in _EVENT_RX.finditer(question):
            out.event = out.event or m[0].rstrip(" ?.,")
            out.spans.append((m.start(1), m.end(1)))
        for m in _EVENT_PREFIX.finditer(question):
            out.event = out.event or m[0]
            out.spans.append((m.start(1), m.end(1) + 1))
    out.spans.sort()
    return out


def strip_period(question: str) -> str:
    """The question with its time phrases removed ("in the third quarter of fiscal 2022" -> "")."""
    for a, b in reversed(parse_time(question).spans):
        question = question[:a] + " " + question[b:]
    return question


# ---- resolving references against the filings ---------------------------------------------------

@dataclass(frozen=True)
class _Filing:
    accn: str
    form: str
    end: pd.Timestamp        # real period end
    nom: pd.Timestamp        # nominal month-end
    fy: int
    q: int


def _filings_by_ticker(chunks, months) -> dict[str, list[_Filing]]:
    seen: dict[str, dict[str, _Filing]] = {}
    for c in chunks:
        if c.accession_no in seen.setdefault(c.ticker, {}):
            continue
        end = pd.Timestamp(c.report_date)
        fy, q = fiscal_label(end, months.get(c.ticker) or 12, c.ticker)
        seen[c.ticker][c.accession_no] = _Filing(c.accession_no, c.form, end, nominal_end(end), fy, q)
    return {t: sorted(fs.values(), key=lambda f: f.end) for t, fs in seen.items()}


def current_window(fs: list[_Filing]) -> list[_Filing]:
    """The latest annual report and every filing after it (or just the latest filing)."""
    annual = [f for f in fs if f.form in ANNUAL_FORMS]
    if not annual:
        return fs[-1:]
    return [f for f in fs if f.end >= annual[-1].end]


def _same_period(fs, chosen):
    """Every filing covering the same period as the chosen ones: a quarter's 10-Q and its
    earnings release share a period end, so picking "the" filing for a period means both."""
    noms = {f.nom for f in chosen}
    return [f for f in fs if f.nom in noms]


def _contains(fs, date):
    hits = [f for f in fs if f.nom >= date and (f.nom - date).days <= _QUARTER_MAX_DAYS]
    return _same_period(fs, hits[:1])


def _select(ref: TimeRef, fs: list[_Filing], fy_month: int | None, anchor: pd.Timestamp, ticker: str | None = None):
    """(filings, status): status is 'ok', 'future' (after the latest loaded period) or 'none'."""
    if not fs:
        return [], "none"
    latest = fs[-1]
    k = ref.kind
    if k == "fiscal":
        if ref.calendar or fy_month is None:
            lab = [(f, *fiscal_label(f.end, 12)) for f in fs]
        else:
            lab = [(f, f.fy, f.q) for f in fs]
        got = [f for f, y, q in lab
               if (ref.first is None or y >= ref.first) and (ref.last is None or y <= ref.last)
               and (ref.quarters is None or q in ref.quarters)]
        latest_y = max(y for _, y, _ in lab)
        if not got and ref.first is not None and ref.first > latest_y:
            return [], "future"
        return got, "ok" if got else "none"
    if k == "qspan":
        lab = ([(f, *fiscal_label(f.end, 12)) for f in fs] if (ref.calendar or fy_month is None)
               else [(f, f.fy, f.q) for f in fs])
        lo, hi = ref.first * 4 + ref.quarters[0], ref.last * 4 + ref.quarters[1]
        got = [f for f, y, q in lab if lo <= y * 4 + q <= hi]
        if not got and lo > max(y * 4 + q for _, y, q in lab):
            return [], "future"
        return got, "ok" if got else "none"
    if k == "range":
        got = [f for f in fs if (ref.start is None or f.nom >= ref.start) and (ref.end is None or f.nom <= ref.end)]
        if ref.end is not None and ref.end_contains:
            got += [f for f in _contains(fs, ref.end) if f not in got]
        if not got and ref.start is not None and ref.start > latest.nom:
            return [], "future"
        return got, "ok" if got else "none"
    if k == "contains":
        date = ref.date
        if date is None:                   # a month with no year: the latest one before the anchor
            y = anchor.year if pd.Timestamp(anchor.year, ref.month, 15) <= anchor else anchor.year - 1
            date = pd.Timestamp(y, ref.month, 15)
        got = _contains(fs, date)
        if not got and date > latest.nom:
            return [], "future"
        return got, "ok" if got else "none"
    if k == "asof":
        got = _same_period(fs, [f for f in fs if f.end <= ref.date + pd.Timedelta(days=7)][-1:])
        return got, "ok" if got else "none"
    if k == "ending":
        t = nominal_end(ref.date + pd.Timedelta(days=_SLACK_DAYS))
        lo = (t - pd.DateOffset(months=ref.n) + pd.offsets.MonthEnd(0)).normalize()
        got = [f for f in fs if lo < f.nom <= t]
        if not got and t > latest.nom:
            return [], "future"
        return got, "ok" if got else "none"
    if k == "month_q":
        got = [f for f in fs if f.nom.month == ref.month and (ref.year is None or f.nom.year == ref.year)]
        if ref.year is None:
            got = _same_period(fs, [f for f in got if f.end <= anchor][-1:])
        elif not got and pd.Timestamp(ref.year, ref.month, 1) > latest.nom:
            return [], "future"
        return got, "ok" if got else "none"
    if k == "holiday":
        years = [ref.year] if ref.year else [anchor.year - i for i in range(0, 4)]
        for y in years:
            got = _contains(fs, pd.Timestamp(y, 12, 25))
            if got and got[0].end <= anchor:
                return got, "ok"
        return [], "future" if ref.year and pd.Timestamp(ref.year, 12, 25) > latest.nom else "none"
    if k == "latest":
        pool = [f for f in fs if f.end <= anchor] or fs
        if ref.form == "annual":
            pool = [f for f in pool if f.form in ANNUAL_FORMS]
        elif ref.form == "quarterly":
            pool = [f for f in pool if f.form.startswith("10-Q")]
        elif ref.form == "call":
            pool = [f for f in pool if f.form == "TRANSCRIPT"]
        # Count periods, not filings: a quarter's 10-Q and its earnings release are one period.
        periods = sorted({f.nom for f in pool})[-ref.n:]
        got = [f for f in pool if f.nom in periods] if ref.form else _same_period(fs, [f for f in pool if f.nom in periods])
        return got, "ok" if got else "none"
    if k == "latest_q":
        got = _same_period(fs, [f for f in fs if f.q == ref.quarters[0] and f.end <= anchor][-1:])
        return got, "ok" if got else "none"
    if k == "fiscal_rel":
        y = fiscal_label(anchor, fy_month or 12, ticker)[0] + ref.offset
        got = [f for f in fs if f.fy == y]
        if not got and y > latest.fy:
            return [], "future"
        return got, "ok" if got else "none"
    if k == "ytd":
        return [f for f in fs if f.fy == latest.fy], "ok"
    if k == "year_ago":
        target = latest.end - pd.Timedelta(days=365)
        near = sorted((abs((f.end - target).days), i) for i, f in enumerate(fs) if f.nom != latest.nom)
        got = _same_period(fs, [fs[near[0][1]]]) if near and near[0][0] <= 45 else []
        return got, "ok" if got else "none"
    if k == "forward":
        return [], "future"
    return [], "none"


@dataclass
class PeriodFilter:
    kept: list               # chunks to search (all chunks when nothing matched)
    matched: bool            # False: no filing fits the window; `kept` is everything and `note` warns
    note: str                # extra lines for the reader, "" if none
    label: str               # the window in words: "fiscal 2025", "the latest 4 quarterly periods"
    source: str              # "named", "default", "all" (change question, no span) or "event"
    spread: bool             # results should come from several filings
    coverage: str = ""       # per company: how many filings, which period ends

    @property
    def explicit(self) -> bool:
        return self.source == "named"


def _coverage(by_ticker: dict[str, list[_Filing]]) -> str:
    parts = []
    for t, fs in sorted(by_ticker.items()):
        if not fs:
            continue
        a, b = fs[0].end, fs[-1].end
        span = f"period ending {a:%Y-%m-%d}" if a == b else f"periods ending {a:%Y-%m-%d} to {b:%Y-%m-%d}"
        parts.append(f"{t}: {len(fs)} filing{'s' if len(fs) > 1 else ''}, {span}")
    return "; ".join(parts)


def _anchor(anchor) -> pd.Timestamp:
    if anchor is None:
        return pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    a = pd.Timestamp(anchor)
    if a.tzinfo is not None:
        a = a.tz_convert("America/New_York").tz_localize(None)
    return a.normalize()


def resolve(chunks, question: str, anchor=None, temporal: bool = False) -> PeriodFilter:
    """The chunks inside the question's time window, per company's own fiscal calendar.
    `anchor` is the as-of moment relative phrases count back from (default: now). `temporal`
    says the question asks about change (rag.TEMPORAL_RE), which widens the default window."""
    chunks = list(chunks)
    parsed = parse_time(question)
    anchor = _anchor(anchor)
    months = fiscal_year_end_months(chunks)
    by_ticker = _filings_by_ticker(chunks, months)
    notes: list[str] = []

    def keep(accns):
        return [c for c in chunks if c.accession_no in accns]

    if parsed.refs:
        label = " and ".join(r.describe() for r in parsed.refs)
        chosen: dict[str, list[_Filing]] = {}
        future, missing = [], []
        for t, fs in by_ticker.items():
            got: list[_Filing] = []
            results = [_select(r, fs, months.get(t), anchor, t) for r in parsed.refs]
            # A future period beside a period that resolved ("2027 expenses on the last earnings
            # call") is what is being forecast, not where to look: the other reference decides.
            # Alone, it widens to the latest filings, where any outlook for it would be.
            resolved = any(status == "ok" and sel for sel, status in results)
            for sel, status in results:
                if status == "future":
                    if resolved:
                        continue
                    sel = current_window(fs)
                    future.append(t)
                got += [f for f in sel if f not in got]
            if got:
                chosen[t] = sorted(got, key=lambda f: f.end)
            else:
                missing.append(t)
        unknown = sorted(t for t in by_ticker if months.get(t) is None)
        if unknown and any(r.kind in ("fiscal", "fiscal_rel", "latest_q", "ytd") and not r.calendar for r in parsed.refs):
            notes.append(f"Fiscal year for {', '.join(unknown)} is unknown (no 10-K loaded), so calendar years were used.")
        notes += [r.note for r in parsed.refs if r.note]
        if future:
            notes.append(f"{label[0].upper() + label[1:]} isn't covered by the loaded filings yet for "
                         f"{', '.join(sorted(set(future)))}, so the latest filings were searched; any outlook "
                         "for that period would be there.")
        if not chosen:
            ends = sorted(f.end for fs in by_ticker.values() for f in fs)
            warn = (f"No loaded filing covers {label} (filings on hand run from periods ending "
                    f"{ends[0]:%Y-%m-%d} to {ends[-1]:%Y-%m-%d}). The passages below are from OTHER periods "
                    f"and do not answer for {label}.") if ends else f"No filings loaded."
            return PeriodFilter(chunks, False, " ".join([warn] + notes), label, "named", True,
                                _coverage(by_ticker))
        if missing:
            notes.append(f"No {', '.join(sorted(missing))} filing covers {label}.")
        accns = {f.accn for fs in chosen.values() for f in fs}
        return PeriodFilter(keep(accns), True, " ".join(notes), label, "named", parsed.spread, _coverage(chosen))

    if parsed.event:
        return PeriodFilter(chunks, True,
                            f'"{parsed.event}" refers to an event the system can\'t date, so all loaded filings '
                            "were searched. Give the period as a date to narrow it (e.g. \"since fiscal 2023\").",
                            "all loaded filings", "event", True, _coverage(by_ticker))
    if temporal:
        return PeriodFilter(chunks, True,
                            "The question asks about change but gives no span, so all loaded filings were searched. "
                            "Add one to narrow it (e.g. \"over the last 4 quarters\", \"since fiscal 2024\").",
                            "all loaded filings", "all", True, _coverage(by_ticker))
    chosen = {t: current_window(fs) for t, fs in by_ticker.items()}
    accns = {f.accn for fs in chosen.values() for f in fs}
    return PeriodFilter(keep(accns), True,
                        "No period named, so the current state was used. Name a period to search others.",
                        "the latest annual report and the quarterly reports after it", "default", False,
                        _coverage(chosen))
