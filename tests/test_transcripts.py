"""Earnings call transcripts: reading, speakers, checks before saving, and search.

The fixtures (tests/fixtures/transcripts/) are invented: a made-up company, people and figures,
in three common layouts, plus a multi-page PDF and a scanned (text-less) PDF. No network, no AI."""
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from copilot.analysis import periods, rag
from copilot.data.transcripts import (QA, REMARKS, Block, DocumentError, find_dates, find_period,
                                      parse_transcript, read_transcript)
from copilot.store import db
from scripts import ingest_transcript as IT

FIX = Path(__file__).parent / "fixtures" / "transcripts"
TODAY = date(2026, 3, 1)


def texts(t):
    return [p.text for p in t.paragraphs]


# ---- reading files ---------------------------------------------------------------------------------

def test_participants_layout_speakers_sides_and_sections():
    t = read_transcript(FIX / "acme_participants.txt", company="Acme Software")
    assert t.speakers == {
        "Lena Ortiz": ("company", "Vice President, Investor Relations"),
        "Ravi Menon": ("company", "Chief Executive Officer"),
        "Dana Whitfield": ("company", "Chief Financial Officer"),
        "Tom Becker": ("analyst", "Northbridge Securities"),
        "Priya Shah": ("analyst", "Harbor Lane Capital"),
    }
    assert [p.section for p in t.paragraphs] == [REMARKS] * 5 + [QA] * 4
    assert t.paragraphs[0].text.startswith("Lena Ortiz (Vice President, Investor Relations): Good afternoon")
    assert t.paragraphs[5].text.startswith("Tom Becker (analyst, Northbridge Securities): Thanks for taking")
    assert not any("Operator" in p.speaker for p in t.paragraphs)          # operator lines dropped
    assert not any("listen-only" in x for x in texts(t))
    assert t.call_date == date(2025, 10, 28)
    assert t.stated_period == (1, 2026, False) and t.stated_period_text == "Q1 2026"
    assert t.warnings == []


def test_pdf_reads_exactly_like_the_text_version():
    """Running header and "Page N of M" footers removed, a paragraph split by a page break joined,
    paragraph breaks found from the layout: the same paragraphs, the same hash."""
    pdf = read_transcript(FIX / "acme_participants.pdf", company="Acme Software")
    txt = read_transcript(FIX / "acme_participants.txt", company="Acme Software")
    assert texts(pdf) == texts(txt)
    assert pdf.text_hash == txt.text_hash
    assert pdf.n_pages == 4 and pdf.paragraphs[0].page == 1      # Lena's paragraph runs onto page 2
    assert [p.page for p in pdf.paragraphs][-1] == 4
    assert not any("Prepared by Example Transcripts" in x or "Page 1 of" in x for x in texts(pdf))
    assert any("running header/footer" in w for w in pdf.warnings)


def test_scanned_pdf_is_rejected_not_half_read():
    with pytest.raises(DocumentError, match="text layer"):
        read_transcript(FIX / "acme_scanned.pdf")


def test_dash_layout_html_with_analyst_suffix_and_trailing_participants_list():
    t = read_transcript(FIX / "acme_dashes.html", company="Acme Software")
    assert t.speakers["Tom Becker"] == ("analyst", "Northbridge Securities")
    assert t.speakers["Dana Whitfield"] == ("company", "Chief Financial Officer")
    assert [p.section for p in t.paragraphs] == [REMARKS] * 3 + [QA] * 2
    # The list printed after the call, and the site text after it, aren't speech.
    assert not any("More ACME analysis" in x for x in texts(t))
    assert t.call_date == date(2025, 7, 29) and t.stated_period == (4, 2025, False)


def test_colon_layout_names_sides_from_operator_introductions():
    t = read_transcript(FIX / "acme_colons.txt", company="Acme Software")
    assert t.speakers["Tom Becker"] == ("analyst", "Northbridge Securities")    # from "...line of Tom Becker with..."
    assert t.speakers["Priya Shah"] == ("analyst", "Harbor Lane Capital")
    assert t.speakers["Ravi Menon"] == ("company", "")                         # spoke in the prepared remarks
    assert t.paragraphs[1].text.startswith("Ravi Menon (Acme Software): Thank you, Lena.")   # ALL CAPS name tidied
    assert [p.section for p in t.paragraphs] == [REMARKS] * 3 + [QA] * 4      # Q&A from the operator's first question
    assert t.stated_period == (2, 2026, True)                                  # "FY26 SECOND QUARTER"


def test_a_heading_with_a_colon_is_not_a_speaker():
    blocks = [Block(x) for x in ["Acme Software Q3 2025 Earnings Call, April 29, 2025",
                                 "Ravi Menon: Revenue grew this quarter.",
                                 "Revenue Growth: this line is a heading, not a person.",
                                 "Ravi Menon: More remarks."]]
    t = parse_transcript(blocks)
    assert list(t.speakers) == ["Ravi Menon"]
    assert "Revenue Growth: this line" in t.paragraphs[0].text or "Revenue Growth: this line" in t.paragraphs[1].text


def test_introduced_analyst_counts_and_a_stray_name_is_a_doubt(tmp_path):
    """Participants-list layout: an analyst not on the list who speaks once is a speaker if the
    operator introduces them; a name-like line that is neither stops the load, since its text would
    otherwise be attributed to the previous speaker."""
    lines = ["Acme Q1 2026 Earnings Call October 28, 2025", "Company Participants", "Ravi Menon - Chief Executive Officer",
             "Operator", "Welcome.", "Ravi Menon", "Our remarks.", "Question-and-Answer Session", "Operator",
             "Our first question comes from Jamie Cole with Ridgeway Partners.", "Jamie Cole", "What about margins?",
             "Ravi Menon", "Stable."]
    t = parse_transcript([Block(x) for x in lines])
    assert t.speakers["Jamie Cole"] == ("analyst", "Ridgeway Partners") and t.doubts == []
    t = parse_transcript([Block(x) for x in lines + ["Sam Ito", "A stray line?"]])
    assert "Sam Ito" in t.doubts[0]
    path = tmp_path / "stray.txt"
    path.write_text("\n\n".join(lines + ["Sam Ito", "A stray line?"]))
    plan = IT.prepare(_db(tmp_path), "ACME", path, today=TODAY)
    assert not plan.ok and any("Sam Ito" in p for p in plan.problems)


def test_text_without_speakers_is_rejected():
    with pytest.raises(DocumentError, match="no speakers"):
        parse_transcript([Block("Acme Software reported revenue of $2.4 billion."), Block("Margins rose.")])


def test_long_turns_are_split_and_every_piece_keeps_its_speaker():
    long = " ".join(f"Sentence number {i} about the business is here." for i in range(80))
    t = parse_transcript([Block("Q1 2026 call, October 28, 2025"), Block("Ravi Menon -- Chief Executive Officer"),
                          Block(long)])
    assert len(t.paragraphs) > 1
    assert all(p.text.startswith("Ravi Menon (Chief Executive Officer): ") for p in t.paragraphs)
    assert " ".join(p.text.split(": ", 1)[1] for p in t.paragraphs) == long


# ---- layouts of transcript services and company sites (invented words, real layouts) ----------

def _no_furniture(t):
    bad = re.compile(r"EXAMPLE|example|Corrected Transcript|Copyright|\(c\)|9:00PM|\(ACME\)|Operator Instructions"
                     r"|\.{6}|DISCUSSION SECTION|ANSWER SECTION|QUESTIONS AND ANSWERS|PARTICIPANTS|DISCLAIMER"
                     r"|Disclaimer|OTHER DECISIONS|DOWNLOAD|ANNUAL REPORT|Shop Devices|Operator Direction|^\S+ [^:]*: \d+ ")
    return [p.text for p in t.paragraphs if bad.search(p.text)]


def test_factset_layout_rules_name_and_title_lines_q_a_marks():
    """Rules between turns, the name on one line and the title under it, a Q or A in the margin,
    two-column participants lists, running header and footer, a turn running onto the next page,
    a disclaimer page."""
    t = read_transcript(FIX / "acme_factset.pdf", company="ACME SOFTWARE CORP")
    assert t.speakers == {
        "Lena Ortiz": ("company", "Vice President-Investor Relations, Acme Software Corp."),
        "Dana Whitfield": ("company", "Chief Financial Officer, Acme Software Corp."),
        "Tom Becker": ("analyst", "Northbridge Securities LLC"),
        "Ravi Menon": ("company", "President, Chief Executive Officer & Director, Acme Software Corp."),
        "Priya Shah": ("analyst", "Harbor Lane Capital Partners LP"),
    }
    assert [p.speaker for p in t.paragraphs] == ["Lena Ortiz", "Dana Whitfield", "Tom Becker", "Dana Whitfield",
                                                 "Ravi Menon", "Priya Shah", "Ravi Menon"]
    assert [p.section for p in t.paragraphs] == [REMARKS] * 2 + [QA] * 5
    assert t.call_date == date(2025, 10, 28) and t.stated_period_text == "Q1 2026"   # "28-Oct-2025"
    assert _no_furniture(t) == [] and t.doubts == []
    assert "Gross margin was 71%." in t.paragraphs[1].text


def test_lseg_layout_name_company_title_lines_and_participants_without_separator():
    t = read_transcript(FIX / "acme_lseg.pdf", company="ACME SOFTWARE CORP")
    assert t.speakers["Ravi Menon"][0] == "company"
    assert t.speakers["Tom Becker"] == ("analyst", "Northbridge Securities LLC")
    # "Director" at a bank is not a company director: the participants list and the firm say so.
    assert t.speakers["Jamie Cole"][0] == "analyst"
    assert [p.section for p in t.paragraphs].count(QA) == 4
    assert _no_furniture(t) == [] and t.doubts == []


def test_company_web_page_main_content_names_with_firms_and_end_line():
    """A saved investor-relations page: menus outside <main>, "NAME:" alone on a line, "NAME, Firm:"
    for analysts, stage directions, and an END line followed by more page content."""
    t = read_transcript(FIX / "acme_ir_page.html", company="ACME SOFTWARE CORP")
    assert t.speakers == {"Lena Ortiz": ("company", ""), "Ravi Menon": ("company", ""),
                          "Dana Whitfield": ("company", ""), "Tom Becker": ("analyst", "Northbridge"),
                          "Priya Shah": ("analyst", "Harbor Lane")}
    assert t.paragraphs[0].text == "Lena Ortiz (Acme Software Corp): Good afternoon and thank you for joining us today."
    assert [p.section for p in t.paragraphs] == [REMARKS] * 5 + [QA] * 5
    assert t.call_date == date(2025, 10, 28) and t.stated_period == (1, 2026, True)
    assert _no_furniture(t) == [] and t.doubts == []
    assert any("main content" in w for w in t.warnings)


def test_a_title_line_starting_with_analyst_is_not_a_participants_heading():
    from copilot.data.transcripts import PART_HEAD_RE
    assert PART_HEAD_RE.match("OTHER PARTICIPANTS") and PART_HEAD_RE.match("Analysts:")
    assert not PART_HEAD_RE.match("Analyst, UBS Securities LLC")


def test_company_key_and_side_from_a_title():
    from copilot.data.transcripts import _role_side, company_key
    assert company_key("JPMORGAN CHASE & CO") == "jpmorganchase" and company_key("Walmart Inc.") == "walmart"
    k = company_key("JPMORGAN CHASE & CO")
    assert _role_side("Chief Financial Officer, JPMorganChase", k) == "company"
    assert _role_side("Analyst, Bank of America Merrill Lynch", k) == "analyst"
    assert _role_side("Mizuho Securities USA LLC - Director", k) == "analyst"      # a firm that isn't the company
    assert _role_side("Chief Financial Officer", k) == "company"                    # no firm: a title
    assert _role_side("CEO, Asset & Wealth Management", k) == "company"


# ---- dates and quarters ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Microsoft Fiscal Year 2026 First Quarter Earnings Conference Call", (1, 2026, True)),
    ("Fourth Quarter and Full Year 2024 Results", (4, 2024, False)),
    ("Q1 FY26 Earnings Call", (1, 2026, True)),
    ("Q3'25 earnings", (3, 2025, False)),
    ("FY 2025 Q4 conference call", (4, 2025, True)),
    ("2Q25 results call", (2, 2025, False)),
    ("the third quarter of fiscal 2025", (3, 2025, True)),
])
def test_find_period(text, expected):
    assert find_period(text)[0] == expected


def test_find_dates():
    assert find_dates("Oct. 29, 2025, 5:30 p.m. ET") == [date(2025, 10, 29)]
    assert find_dates("29 October 2025") == [date(2025, 10, 29)]
    assert find_dates("2025-10-29 and 10/29/2025") == [date(2025, 10, 29)]
    assert find_dates("Copyright 2025") == []


# ---- checks before saving, and storage ------------------------------------------------------------

def _db(tmp_path, with_10k=True):
    con = db.connect(tmp_path / "t.duckdb")
    db.upsert_company(con, "ACME", 1234, "Acme Software")
    rows = [("q1", "10-Q", "2025-09-30", "2025-10-29")]
    if with_10k:
        rows += [("k25", "10-K", "2025-06-30", "2025-07-30"), ("k24", "10-K", "2024-06-30", "2024-07-30")]
    for a, f, d, acc in rows:
        con.execute("INSERT INTO filings (accession_no, ticker, form, report_date, accepted_at_utc) VALUES (?,?,?,?,?)",
                    [a, "ACME", f, d, pd.Timestamp(acc) + pd.Timedelta(hours=21)])
    con.executemany("INSERT INTO sections VALUES (?,?,?,?)", [
        ("k25", "mdna", 0, "Annual MD&A text about revenue."), ("q1", "mdna", 0, "Quarter MD&A text about revenue.")])
    return con


def _load(con, name, **kw):
    plan = IT.prepare(con, "ACME", FIX / name, today=TODAY, **kw)
    assert plan.ok, IT.report(plan)
    return IT.save(con, plan)


def test_prepare_checks_pass_and_quarter_comes_from_the_fiscal_calendar(tmp_path):
    con = _db(tmp_path)
    plan = IT.prepare(con, "ACME", FIX / "acme_participants.pdf", today=TODAY)
    assert plan.ok
    assert plan.period_label == "Q1 fiscal 2026" and plan.period_end == pd.Timestamp("2025-09-30")
    assert plan.period_check.startswith("matches the transcript")
    assert plan.available_utc == datetime.fromisoformat("2025-10-29 03:59+00:00")   # 23:59 Eastern on the call day
    assert "Tom Becker (Northbridge Securities)" in IT.report(plan)


@pytest.mark.parametrize("name", ["acme_factset.pdf", "acme_lseg.pdf", "acme_ir_page.html"])
def test_every_layout_passes_the_checks_before_saving(tmp_path, name):
    plan = IT.prepare(_db(tmp_path), "ACME", FIX / name, today=TODAY)
    assert plan.ok, IT.report(plan)
    assert plan.call_date == date(2025, 10, 28) and plan.period_label == "Q1 fiscal 2026"


def test_no_10k_means_no_fiscal_calendar_and_no_load(tmp_path):
    plan = IT.prepare(_db(tmp_path, with_10k=False), "ACME", FIX / "acme_participants.txt", today=TODAY)
    assert not plan.ok and "fiscal calendar is unknown" in plan.blockers[0]


def test_disagreements_stop_the_load(tmp_path):
    con = _db(tmp_path)
    plan = IT.prepare(con, "ACME", FIX / "acme_participants.txt", call_date=date(2025, 10, 30), today=TODAY)
    assert any("not the date in the transcript" in p for p in plan.problems)
    # The transcript says Q1 2026; a quarter end that makes it Q4 fiscal 2025 disagrees.
    plan = IT.prepare(con, "ACME", FIX / "acme_participants.txt", period_end=date(2025, 6, 30), today=TODAY)
    assert any('says "Q1 2026"' in p for p in plan.problems)
    plan = IT.prepare(con, "ACME", FIX / "acme_participants.txt", today=date(2025, 10, 1))
    assert any("in the future" in p for p in plan.blockers)


def test_save_list_duplicate_and_remove(tmp_path):
    con = _db(tmp_path)
    accn = _load(con, "acme_participants.pdf")
    assert accn == "transcript:ACME:20251028"
    df = db.transcripts(con, "ACME")
    assert df.iloc[0]["paragraphs"] == 9 and df.iloc[0]["period_label"] == "Q1 fiscal 2026"
    # The same call again, as text instead of PDF: identical paragraphs, nothing to do.
    assert IT.prepare(con, "ACME", FIX / "acme_participants.txt", today=TODAY).duplicate
    # A different text for the same call needs --replace.
    other = tmp_path / "edited.txt"
    other.write_text((FIX / "acme_participants.txt").read_text().replace("solid start", "strong start"))
    plan = IT.prepare(con, "ACME", other, today=TODAY)
    assert any("--replace" in b for b in plan.blockers)
    assert IT.prepare(con, "ACME", other, replace=True, today=TODAY).ok
    # Pages and speakers are kept per paragraph.
    rows = con.execute("SELECT section, para_idx, page, speaker, side FROM doc_paragraphs ORDER BY section, para_idx").fetchall()
    assert rows[0] == ("call_qa", 0, 3, "Tom Becker", "analyst")
    assert db.delete_document(con, accn)
    for table in ("filings", "sections", "documents", "doc_paragraphs"):
        assert con.execute(f"SELECT count(*) FROM {table} WHERE accession_no = ?", [accn]).fetchone()[0] == 0
    with pytest.raises(ValueError):
        db.delete_document(con, "q1")                                     # never an SEC filing


def test_two_calls_for_one_quarter_is_a_problem(tmp_path):
    con = _db(tmp_path)
    _load(con, "acme_participants.txt")
    moved = tmp_path / "moved.txt"
    moved.write_text((FIX / "acme_participants.txt").read_text().replace("October 28, 2025", "October 30, 2025"))
    plan = IT.prepare(con, "ACME", moved, today=TODAY)
    assert any("another call for Q1 fiscal 2026" in p for p in plan.problems)


def test_transcripts_are_search_only(tmp_path):
    con = _db(tmp_path)
    accn = _load(con, "acme_participants.txt")
    assert db.load_sections(con, accn) == {}                              # change detection and briefs don't see them
    assert set(db.load_sections(con, accn, include_search_only=True)) == {REMARKS, QA}


# ---- search ---------------------------------------------------------------------------------------

def test_search_labels_pages_and_time_windows(tmp_path):
    con = _db(tmp_path)
    for name in ("acme_dashes.html", "acme_participants.pdf", "acme_colons.txt"):
        _load(con, name)
    chunks = rag.build_chunks(db.sections_for_rag(con, ["ACME"]))
    tr = [c for c in chunks if c.form == "TRANSCRIPT"]
    q1_qa = [c for c in tr if c.accession_no == "transcript:ACME:20251028" and c.section == QA]
    assert rag.chunk_label(q1_qa[0]).startswith("ACME earnings call transcript, quarter ending 2025-09-30, Q&A, page")
    assert all(c.pages == () for c in tr if c.accession_no != "transcript:ACME:20251028")   # HTML/text: no pages
    # A quarter means its 10-Q and its call; "the last call" means only the call.
    pf = periods.resolve(chunks, "What did they say about pricing in Q1 fiscal 2026?", pd.Timestamp("2026-02-15"))
    assert {c.accession_no for c in pf.kept} == {"q1", "transcript:ACME:20251028"}
    pf = periods.resolve(chunks, "What did the CFO say on the last earnings call?", pd.Timestamp("2026-02-15"))
    assert {c.accession_no for c in pf.kept} == {"transcript:ACME:20260128"} and pf.label == "the latest earnings call"


def test_a_forecast_year_does_not_widen_a_named_call(tmp_path):
    """ "2027 expenses on the last earnings call": 2027 is what is forecast, the call is where to
    look. Found on real JPM data: the future year used to pull in every recent filing."""
    con = _db(tmp_path)
    for name in ("acme_dashes.html", "acme_participants.txt", "acme_colons.txt"):
        _load(con, name)
    chunks = rag.build_chunks(db.sections_for_rag(con, ["ACME"]))
    pf = periods.resolve(chunks, "What did they say about fiscal 2028 margins on the last earnings call?",
                         pd.Timestamp("2026-02-15"))
    assert {c.accession_no for c in pf.kept} == {"transcript:ACME:20260128"}
    pf = periods.resolve(chunks, "What is the outlook for fiscal 2028?", pd.Timestamp("2026-02-15"))
    assert "q1" in {c.accession_no for c in pf.kept} and "isn't covered" in pf.note   # alone: unchanged


def test_as_of_sees_a_call_only_once_it_was_public(tmp_path):
    con = _db(tmp_path)
    _load(con, "acme_participants.txt")
    before = db.sections_for_rag(con, ["ACME"], as_of=pd.Timestamp("2025-10-29 03:00"))     # UTC, 23:00 ET on the call day
    after = db.sections_for_rag(con, ["ACME"], as_of=pd.Timestamp("2025-10-29 04:00"))
    assert "transcript:ACME:20251028" not in set(before.accession_no)
    assert "transcript:ACME:20251028" in set(after.accession_no)


def test_answer_prompt_gets_the_transcript_note_only_when_a_transcript_is_cited(tmp_path):
    from copilot.analysis import qa

    class Echo:
        def __init__(self):
            self.prompts = []

        def call_text(self, system, prompt):
            self.prompts.append(prompt)
            return "Nothing to add [R1]."

    con = _db(tmp_path)
    _load(con, "acme_participants.txt")
    chunks = rag.build_chunks(db.sections_for_rag(con, ["ACME"]))
    llm = Echo()
    qa.answer_from_chunks(chunks, "What did the CFO say about capital expenditures in Q1 fiscal 2026?", llm,
                          anchor=pd.Timestamp("2026-02-15"), retry=False)
    assert "SOURCE NOTE:" in llm.prompts[0] and "earnings call transcript" in llm.prompts[0]
    filings_only = [c for c in chunks if c.form != "TRANSCRIPT"]
    llm2 = Echo()
    qa.answer_from_chunks(filings_only, "What did the MD&A say about revenue in Q1 fiscal 2026?", llm2,
                          anchor=pd.Timestamp("2026-02-15"), retry=False)
    assert "SOURCE NOTE:" not in llm2.prompts[0]


# ---- evaluating search on transcripts -------------------------------------------------------------

def test_speaker_at_reads_the_label_in_force_at_a_position():
    from scripts.rag_eval import speaker_at
    text = ("Tom Becker (analyst, Northbridge Securities LLC): You said $2 billion on AI. "
            "Dana Whitfield (Chief Financial Officer, Acme Software Corp.): It was closer to $700 million. "
            "This is what Dave is going to add. Ravi E. Menon: Agreed.")
    assert speaker_at(text, text.index("$2 billion")) == "Tom Becker"
    assert speaker_at(text, text.index("$700 million")) == "Dana Whitfield"
    assert speaker_at(text, text.index("Agreed")) == "Ravi E. Menon"   # not "add. ..." or "This is ..."


def test_eval_counts_an_analysts_premise_as_a_miss(tmp_path):
    """The answer's words said only by an analyst (or found only in a filing) are not a hit."""
    from scripts import rag_eval as E
    con = _db(tmp_path)
    _load(con, "acme_participants.txt")
    r = rag.Retriever(rag.build_chunks(db.sections_for_rag(con, ["ACME"])), anchor=pd.Timestamp("2026-02-15"))
    q = {"ticker": "ACME", "kind": "analyst premise", "q": "What did Acme say about a capex ceiling of $900 million?",
         "answer": "900 million", "form": "TRANSCRIPT"}
    row, _ = E.score_question(r, q)
    assert row["hit"] and row["found_text"]
    row, _ = E.score_question(r, dict(q, speaker="Dana Whitfield"))         # only Tom Becker said it
    assert not row["hit"] and row["found_text"]
    row, _ = E.score_question(r, dict(q, answer="sequentially", speaker="Dana Whitfield"))
    assert row["hit"]
    row, _ = E.score_question(r, dict(q, answer="Quarter MD&A", form="TRANSCRIPT"))   # in the 10-Q only
    assert not row["hit"]


def test_eval_question_files_are_well_formed():
    import json
    for name in ("rag_transcripts.json", "agent_transcripts.json"):
        items = json.loads((Path(__file__).parents[1] / "eval" / name).read_text())
        assert items and all("q" in it for it in items)
        for it in items:
            for pat in [it.get("answer", "")] + it.get("must_cite", []) + [it.get("speaker", "")]:
                re.compile(pat)
