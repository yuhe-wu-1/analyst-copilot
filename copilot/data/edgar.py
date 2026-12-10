"""EDGAR access: company lookup, filing lists with acceptance timestamps, documents and exhibits.

Point-in-time rule: every filing is keyed on its ACCEPTANCE datetime (when it became public),
never on its period end. The two are weeks apart, and confusing them is the classic look-ahead bug.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

from copilot import config
from copilot.data.http import SecClient

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_EXTRA_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_BASE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}"

DAY = 86_400
PREDECESSORS_FILE = Path(__file__).with_name("predecessors.json")


def load_predecessors(path: Path = PREDECESSORS_FILE) -> dict[str, list[tuple[int, date]]]:
    """{ticker: [(old CIK, date from which the old CIK's filings are no longer the company's)]}."""
    raw = json.loads(path.read_text()) if path.exists() else {}
    return {t.upper(): [(int(p["cik"]), date.fromisoformat(p["until"])) for p in ps]
            for t, ps in raw.items() if not t.startswith("_")}
ET = ZoneInfo(config.EASTERN)

# Verified against filing SGML headers (which are in Eastern time): the submissions API's
# acceptanceDateTime really is UTC, as its "Z" suffix says. Re-check with --check-tz if in doubt.
ACCEPTANCE_WALLCLOCK_IS_EASTERN = False


@dataclass(frozen=True)
class Filing:
    cik: int
    ticker: str
    accession_no: str          # e.g. 0000320193-24-000123
    form: str                  # 10-K, 10-Q, 8-K, 10-K/A ...
    filing_date: date
    report_date: date | None   # period end
    accepted_at: datetime      # timezone-aware, UTC
    primary_document: str
    items: str                 # 8-K item codes, e.g. "2.02,9.01"
    is_xbrl: bool

    @property
    def acc_nodash(self) -> str:
        return self.accession_no.replace("-", "")

    @property
    def base_url(self) -> str:
        return ARCHIVE_BASE.format(cik=self.cik, acc_nodash=self.acc_nodash)

    @property
    def url(self) -> str:
        return f"{self.base_url}/{self.primary_document}"

    @property
    def index_url(self) -> str:
        return f"{self.base_url}/{self.accession_no}-index.htm"

    @property
    def accepted_at_et(self) -> datetime:
        return self.accepted_at.astimezone(ET)

    @property
    def is_earnings_release(self) -> bool:
        return self.form.startswith("8-K") and "2.02" in self.items.split(",")


def parse_acceptance(raw: str, wallclock_is_eastern: bool = ACCEPTANCE_WALLCLOCK_IS_EASTERN) -> datetime:
    """Parse '2024-11-01T16:01:36.000Z' into an aware UTC datetime."""
    naive = datetime.strptime(raw[:19], "%Y-%m-%dT%H:%M:%S")
    tz = ET if wallclock_is_eastern else timezone.utc
    return naive.replace(tzinfo=tz).astimezone(timezone.utc)


def _to_date(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


class Edgar:
    def __init__(self, client: SecClient, predecessors: dict | None = None):
        self.client = client
        self._ticker_map: dict[str, tuple[int, str]] | None = None
        self.predecessors = load_predecessors() if predecessors is None else predecessors

    def sources(self, ticker: str) -> list[tuple[int, date | None]]:
        """(CIK, cut-off) for every registration that filed the company's reports: the current CIK
        (no cut-off) and any predecessors (filings before their cut-off date only)."""
        return [(self.ticker_to_cik(ticker), None)] + self.predecessors.get(ticker.upper(), [])

    # ---------- companies ----------
    def _load_ticker_map(self) -> dict[str, tuple[int, str]]:
        if self._ticker_map is None:
            raw = self.client.get_json(TICKER_MAP_URL, ttl_seconds=7 * DAY)
            self._ticker_map = {
                row["ticker"].upper(): (int(row["cik_str"]), row["title"]) for row in raw.values()
            }
        return self._ticker_map

    def ticker_to_cik(self, ticker: str) -> int:
        try:
            return self._load_ticker_map()[ticker.upper()][0]
        except KeyError:
            raise KeyError(f"Ticker {ticker!r} not in SEC ticker map (delisted or renamed?)") from None

    def company_name(self, ticker: str) -> str:
        return self._load_ticker_map()[ticker.upper()][1]

    # ---------- filing index ----------
    def submissions(self, cik: int) -> dict:
        # Changes whenever the company files, so: 1-day TTL plus a frozen daily snapshot.
        return self.client.get_json(SUBMISSIONS_URL.format(cik=cik), ttl_seconds=DAY, snapshot=True)

    def _all_filing_rows(self, cik: int) -> list[dict]:
        """The API returns ~1,000 recent filings inline; older ones live in extra files."""
        sub = self.submissions(cik)
        blocks = [sub["filings"]["recent"]]
        for extra in sub["filings"].get("files", []):
            blocks.append(self.client.get_json(
                SUBMISSIONS_EXTRA_URL.format(name=extra["name"]), ttl_seconds=30 * DAY
            ))
        rows = []
        for block in blocks:
            n = len(block["accessionNumber"])
            for i in range(n):
                rows.append({k: (v[i] if isinstance(v, list) and len(v) == n else None)
                             for k, v in block.items()})
        return rows

    def filings(
        self,
        ticker: str,
        forms: tuple[str, ...] = ("10-K", "10-Q"),
        start: date | None = None,
        end: date | None = None,
        include_amendments: bool = False,
    ) -> list[Filing]:
        """Filings for a ticker, oldest first, filtered by form and filing date. Includes filings
        made under a predecessor CIK before the company re-registered (predecessors.json)."""
        wanted = set(forms)
        if include_amendments:
            wanted |= {f"{f}/A" for f in forms}
        out, seen = [], set()
        for cik, until in self.sources(ticker):
            for r in self._all_filing_rows(cik):
                if r["form"] not in wanted or r["accessionNumber"] in seen:
                    continue
                fdate = _to_date(r["filingDate"])
                if (start and fdate < start) or (end and fdate > end) or (until and fdate >= until):
                    continue
                seen.add(r["accessionNumber"])
                out.append(Filing(
                    cik=cik,
                    ticker=ticker.upper(),
                    accession_no=r["accessionNumber"],
                    form=r["form"],
                    filing_date=fdate,
                    report_date=_to_date(r.get("reportDate")),
                    accepted_at=parse_acceptance(r["acceptanceDateTime"]),
                    primary_document=r["primaryDocument"],
                    items=r.get("items") or "",
                    is_xbrl=bool(r.get("isXBRL")),
                ))
        out.sort(key=lambda f: f.accepted_at)
        return out

    # ---------- documents ----------
    def document(self, filing: Filing) -> bytes:
        return self.client.get_bytes(filing.url)  # immutable once filed: cache forever

    def exhibits(self, filing: Filing) -> list[dict]:
        """Rows from the filing index page: seq, description, document, type, url."""
        html = self.client.get_text(filing.index_url)
        soup = BeautifulSoup(html, "lxml")
        rows = []
        for tr in soup.select("table tr"):
            cells = tr.find_all("td")
            if len(cells) < 4:
                continue
            link = cells[2].find("a")
            if not link or not link.get("href"):
                continue
            href = link["href"]
            if "/ix?doc=" in href:  # inline-XBRL viewer link -> plain archive path
                href = href.split("/ix?doc=")[1]
            rows.append({
                "seq": cells[0].get_text(strip=True),
                "description": cells[1].get_text(strip=True),
                "document": link.get_text(strip=True),
                "type": cells[3].get_text(strip=True),
                "url": "https://www.sec.gov" + href if href.startswith("/") else href,
            })
        return rows

    def documents(self, filing: Filing) -> list[tuple[str, str]]:
        """(document type, url) for each document in a filing: "10-K" for the main document,
        "EX-13" for an annual report to shareholders, and so on."""
        return [(r["type"].upper(), r["url"]) for r in self.exhibits(filing)]

    def press_release(self, filing: Filing) -> bytes | None:
        """The EX-99.1 earnings press release attached to an 8-K Item 2.02, if present."""
        if not filing.is_earnings_release:
            return None
        for ex in self.exhibits(filing):
            if ex["type"].upper().startswith("EX-99"):
                return self.client.get_bytes(ex["url"])
        return None

    # ---------- timestamp verification ----------
    def header_acceptance(self, filing: Filing) -> datetime | None:
        """Acceptance time from the SGML header, which EDGAR records in Eastern time."""
        url = f"{filing.base_url}/{filing.accession_no}.hdr.sgml"
        try:
            text = self.client.get_text(url)
        except Exception:
            return None
        m = re.search(r"<ACCEPTANCE-DATETIME>\s*(\d{14})", text)
        if not m:
            return None
        naive = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
        return naive.replace(tzinfo=ET).astimezone(timezone.utc)
