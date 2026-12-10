from copilot.data.sections import html_to_lines, parse_filing

TEN_K = """
<html><body>
<div style="display:none"><ix:header>hidden xbrl context 12345</ix:header></div>
<p>TABLE OF CONTENTS</p>
<table>
  <tr><td>Item 1A.</td><td>Risk Factors</td><td>12</td></tr>
  <tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>25</td></tr>
  <tr><td>Item 7.</td><td>Management's Discussion and Analysis</td><td>30</td></tr>
</table>
<p><b>Item 1A.</b></p>
<p>Risk Factors</p>
<p>Our business depends on a small number of customers, and the loss of any of them could
materially reduce our revenue and harm our results of operations in future periods.</p>
<p>We face intense competition in all of our markets from companies with greater resources,
broader product lines and longer operating histories than ours.</p>
<p>12</p>
<p>Item 1B. Unresolved Staff Comments</p>
<p>None.</p>
<table><tr><td><b>Item 7.</b></td><td><b>Management's Discussion and Analysis of Financial Condition</b></td></tr></table>
<p>Net sales increased during fiscal 2024 driven by higher demand for services, partially
offset by lower hardware volumes in several regions compared with the prior year.</p>
<table>
  <tr><td>Net sales</td><td>$</td><td>94,930</td><td>$</td><td>89,498</td></tr>
  <tr><td>Cost of sales</td><td>$</td><td>50,318</td><td>$</td><td>48,120</td></tr>
</table>
<p>Gross margin percentage was broadly stable as favorable mix offset higher component costs.</p>
<p>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</p>
<p>We are exposed to interest rate and foreign exchange risk.</p>
<p>Item 8. Financial Statements and Supplementary Data</p>
<p>See the notes.</p>
</body></html>
"""


def test_hidden_xbrl_and_page_numbers_removed():
    lines = html_to_lines(TEN_K)
    assert not any("hidden xbrl" in ln for ln in lines)
    assert "12" not in lines


def test_numeric_table_dropped_text_table_kept():
    lines = html_to_lines(TEN_K)
    assert not any("94,930" in ln for ln in lines)
    assert any(ln.startswith("Item 7.") for ln in lines)  # heading lived inside a layout table


def test_body_chosen_over_table_of_contents():
    parsed = parse_filing(TEN_K, "10-K")
    risk = parsed.sections["risk_factors"]
    assert len(risk) == 2
    assert risk[0].startswith("Our business depends")


def test_title_on_next_line_not_kept_as_paragraph():
    parsed = parse_filing(TEN_K, "10-K")
    assert parsed.sections["risk_factors"][0] != "Risk Factors"


def test_mdna_bounded_by_next_item():
    parsed = parse_filing(TEN_K, "10-K")
    mdna = parsed.text("mdna")
    assert "Net sales increased" in mdna
    assert "Gross margin percentage" in mdna
    assert "interest rate and foreign exchange" not in mdna
    assert "interest rate and foreign exchange" in parsed.text("market_risk")


def test_warnings_for_short_sections():
    parsed = parse_filing(TEN_K, "10-K")
    # The synthetic sections are short, so the parser should say so rather than stay silent.
    assert any("short section" in w for w in parsed.warnings)


def test_ten_q_disambiguates_item_numbers():
    html = """
    <p>PART I</p>
    <p>Item 1. Financial Statements</p><p>Condensed statements follow in this quarterly report.</p>
    <p>Item 2. Management's Discussion and Analysis</p>
    <p>Revenue grew in the quarter on stronger subscription renewals and new enterprise customers.</p>
    <p>PART II</p>
    <p>Item 1. Legal Proceedings</p><p>We are party to ordinary course litigation matters.</p>
    <p>Item 1A. Risk Factors</p><p>There have been no material changes to our risk factors.</p>
    <p>Item 2. Unregistered Sales of Equity Securities</p><p>None.</p>
    """
    parsed = parse_filing(html, "10-Q")
    assert "subscription renewals" in parsed.text("mdna")
    assert "ordinary course litigation" in parsed.text("legal")
    assert "no material changes" in parsed.text("risk_factors")
    assert "ordinary course" not in parsed.text("financial_statements")


def test_empty_document_warns():
    assert parse_filing("<html></html>", "10-K").warnings


def test_running_page_headers_do_not_cut_sections():
    """Filers like Microsoft repeat 'PART I / Item 1A' at the top of every page."""
    para = ("Competition among platform-based ecosystems is intense and our results could suffer "
            "if we fail to attract and retain developers, partners and customers over time. ")
    html = "<p>Item 1A. Risk Factors</p>"
    for page in range(5):
        html += f"<p>PART I</p><p>Item 1A</p><p>{para}Page {page} text.</p>"
    html += "<p>Item 1B. Unresolved Staff Comments</p><p>None.</p>"
    parsed = parse_filing(html, "10-K")
    risk = parsed.sections["risk_factors"]
    assert len(risk) == 5                                   # all five pages, not just the first
    assert not any(p.strip().lower().startswith(("item 1a", "part i")) for p in risk)
    assert "None." not in risk


def test_same_item_separated_by_other_items_is_not_merged():
    # 10-Q Part I Item 1 and Part II Item 1 share a number but are different sections.
    html = """<p>Item 1. Financial Statements</p><p>Statements text is here for the quarter.</p>
    <p>Item 2. Management's Discussion and Analysis</p><p>Discussion of results for the quarter.</p>
    <p>Item 1. Legal Proceedings</p><p>Legal matters described here for the quarter.</p>"""
    parsed = parse_filing(html, "10-Q")
    assert "Legal matters" in parsed.text("legal")
    assert "Legal matters" not in parsed.text("mdna")


PARA = ("Our results depend on continued demand for cloud services and on our ability to manage "
        "capacity, pricing and competition across regions over the coming fiscal periods. ")


def test_page_header_just_above_real_heading():
    """Microsoft-style: the page header 'Item 7' sits directly above the real Item 7 heading."""
    html = (f"<p>Item 1A. Risk Factors</p><p>{PARA}</p>"
            f"<p>PART II</p><p>Item 7</p>"
            f"<p>Item 7. Management's Discussion and Analysis of Financial Condition</p><p>{PARA}A.</p>"
            f"<p>PART II</p><p>Item 7</p><p>{PARA}B.</p>"
            f"<p>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</p><p>Rates.</p>")
    parsed = parse_filing(html, "10-K")
    mdna = parsed.sections["mdna"]
    assert len(mdna) == 2 and mdna[0].endswith("A.") and mdna[1].endswith("B.")
    assert parsed.sections["risk_factors"] == [PARA.strip()]


def test_titled_page_header_repeated_each_page():
    html = "<p>Item 1A. Risk Factors</p>"
    for page in range(4):
        html += f"<p>ITEM 1A. RISK FACTORS</p><p>{PARA}page {page}.</p>"
    html += "<p>Item 1B. Unresolved Staff Comments</p><p>None.</p>"
    parsed = parse_filing(html, "10-K")
    assert len(parsed.sections["risk_factors"]) == 4


def test_multi_item_page_headers_dropped():
    """Microsoft labels pages that span items like 'Item 1B, 1C' or 'Item 9B, 9C, 10, 11'."""
    html = (f"<p>Item 1A. Risk Factors</p><p>{PARA}</p><p>Item 1B, 1C</p>"
            f"<p>Item 1B. Unresolved Staff Comments</p><p>None.</p>")
    parsed = parse_filing(html, "10-K")
    assert parsed.sections["risk_factors"] == [PARA.strip()]


def test_paragraphs_split_by_page_breaks_are_rejoined():
    first = ("As described in our Current Report on Form 8-K filed with the Securities and Exchange "
             "Commission on January 19, 2024, a threat actor used a password spray attack to compromise a legacy test account and gained access to email accounts belonging to our senior leadership team and")
    html = ("<p>Item 1A. Risk Factors</p>"
            "<p>As described in our Current Report on Form 8-K filed with the Securities and Exchange</p>"
            "<p>Item 1A</p>"   # page header in the middle of the sentence
            "<p>Commission on January 19, 2024, a threat actor used a password spray attack to compromise "
            "a legacy test account and gained access to email accounts belonging to our senior leadership team and</p>"
            "<p>employees in our cybersecurity, legal, and other functions.</p>"
            "<p>STRATEGIC AND COMPETITIVE RISKS</p>"
            f"<p>{PARA}</p>"
            "<p>Item 1B. Unresolved Staff Comments</p><p>None.</p>")
    risk = parse_filing(html, "10-K").sections["risk_factors"]
    assert risk[0].startswith("As described") and risk[0].endswith("other functions.")
    assert risk[1] == "STRATEGIC AND COMPETITIVE RISKS"      # short heading: not merged
    assert len(risk) == 3


def test_page_headers_glued_to_paragraphs_are_stripped_but_positions_kept():
    from copilot.data.sections import strip_page_headers
    paras = ["Apple Inc. | 2023 Form 10-K | 1 Services Advertising The Company sells ads.",
             "Apple Inc. | Q3 2026 Form 10-Q | 12",                  # header only: kept, so positions don't move
             "Results | by segment | 2024 compared with 2023",        # ordinary text with bars: untouched
             "Plain text."]
    out = strip_page_headers(paras)
    assert out == ["Services Advertising The Company sells ads.", "Apple Inc. | Q3 2026 Form 10-Q | 12",
                   "Results | by segment | 2024 compared with 2023", "Plain text."]
    assert len(out) == len(paras)


# --- Layouts where the "Item N" headings point elsewhere (Intel, JPM, NVIDIA) -------------------

LONG = " ".join(["Revenue grew strongly as demand for data center products increased across regions."] * 30)


def _html(*lines):
    return "".join(f"<p>{x}</p>" for x in lines)


def test_item_headings_only_in_an_index_at_the_end_use_the_body_titles():
    # Intel: the body has its own headings; "Item 7 ... Pages 20-40" exists only in a final index.
    html = _html("Management's Discussion and Analysis", "Overview", *[LONG] * 6,
                 "Risk Factors", "MD&A Management's Discussion and Analysis", *[LONG] * 8,   # a glossary entry, not a heading
                 "Item 1A. Risk Factors Pages 37 - 51", "Item 7. Management's Discussion and Analysis Pages 20 - 36")
    p = parse_filing(html, "10-K")
    assert p.sections["mdna"][0] == "Overview" and len(p.text("mdna")) > 10_000
    assert len(p.sections["mdna"]) == 7               # the glossary entry didn't start a second MD&A
    assert len(p.text("risk_factors")) > 15_000        # ...it's just a line of text in the risk section
    assert any(w.startswith("used fallback") for w in p.warnings)


def test_repeated_running_headers_are_one_section():
    # JPM: "Management's discussion and analysis" printed at the top of every MD&A page.
    pages = []
    for _ in range(6):
        pages += ["Management\u2019s discussion and analysis", LONG]
    html = _html("Item 7. Management\u2019s Discussion and Analysis.", "See pages 50-164 of the Annual Report.",
                 "Item 8. Financial Statements.", "See pages 165-300.", *pages,
                 "Report of Independent Registered Public Accounting Firm", *[LONG] * 10)
    p = parse_filing(html, "10-K")
    assert len(p.sections["mdna"]) >= 5                                # all six pages, not one
    assert not any(x.startswith("Management\u2019s discussion") for x in p.sections["mdna"])
    assert len(p.text("financial_statements")) > 20_000


def test_mdna_with_no_heading_found_from_the_table_of_contents():
    # JPM 10-Q: the contents list MD&A's subsections; the body starts with the first one.
    html = _html("Item 2. Management\u2019s Discussion and Analysis.", "Consolidated Financial Highlights 3",
                 "Introduction 4", "Executive Overview 5", "Item 3. Quantitative and Qualitative Disclosures. 201",
                 "Consolidated financial highlights (unaudited)", *[LONG] * 4,
                 "Consolidated statements of income (unaudited)", *[LONG] * 5)
    p = parse_filing(html, "10-Q")
    assert p.sections["mdna"][0] == "Consolidated financial highlights (unaudited)"
    assert len(p.text("mdna")) > 5_000 and len(p.text("financial_statements")) > 10_000


def test_financial_statements_under_item_15():
    # NVIDIA: Item 8 says the statements are elsewhere; they sit under Item 15.
    html = _html("Item 7. Management's Discussion and Analysis", *[LONG] * 6,
                 "Item 8. Financial Statements and Supplementary Data", "See our Consolidated Financial Statements.",
                 "Item 9. Changes in and Disagreements with Accountants", "None.",
                 "Item 15. Exhibits and Financial Statement Schedules", *[LONG] * 10)
    p = parse_filing(html, "10-K")
    assert len(p.text("financial_statements")) > 20_000


def test_normal_filings_never_use_the_fallback():
    p = parse_filing(TEN_K, "10-K")
    assert not any(w.startswith("used fallback") for w in p.warnings)


def test_sections_incorporated_from_the_annual_report_exhibit():
    from copilot.data.sections import merge_annual_report, sections_needing_annual_report
    main = _html("Item 7. Management's Discussion and Analysis",
                 "Refer to pages 6 through 38 of IBM's 2025 Annual Report to Stockholders, incorporated by reference.",
                 "Item 8. Financial Statements and Supplementary Data",
                 "Refer to pages 39 through 120 of the Annual Report, incorporated by reference.",
                 "Item 9. Changes in and Disagreements with Accountants", "None.")
    p = parse_filing(main, "10-K")
    assert {"mdna", "financial_statements"} <= set(sections_needing_annual_report(p))
    exhibit = _html("Management Discussion", "Snapshot", *[LONG] * 6,
                    "Report of Independent Registered Public Accounting Firm", *[LONG] * 12)
    p = merge_annual_report(p, exhibit)
    assert p.sections["mdna"][0] == "Snapshot" and len(p.text("mdna")) > 10_000
    assert len(p.text("financial_statements")) > 20_000
    assert not any(w.startswith("short section: mdna") for w in p.warnings)    # warning cleared once fixed
    assert any("EX-13" in w for w in p.warnings)


def test_a_normal_10k_never_asks_for_the_exhibit():
    from copilot.data.sections import sections_needing_annual_report
    assert sections_needing_annual_report(parse_filing(TEN_K, "10-K")) == []


def test_item_heading_with_the_wrong_number_is_matched_by_title():
    # Realty Income's 2025 10-Qs head their MD&A "Item 7:" (the 10-K number; a 10-Q's is Item 2).
    html = _html("Item 1: Financial Statements", *[LONG] * 6,
                 "Item 7: Management\u2019s Discussion and Analysis of Financial Condition and Results of Operations",
                 *[LONG] * 4, "Item 3: Quantitative and Qualitative Disclosures about Market Risk", "Rates.",
                 "Item 4: Controls and Procedures", "Effective.")
    p = parse_filing(html, "10-Q")
    assert len(p.text("mdna")) > 5_000                                     # found under its wrong number
    assert len(p.text("financial_statements")) < len(LONG) * 7             # and no longer inside the statements


def test_running_header_that_starts_with_a_title_and_adds_the_company_name():
    # IBM's annual report: "6 Management Discussion International Business Machines Corporation ..."
    from copilot.data.sections import merge_annual_report
    pages = []
    for page in range(6, 12):
        pages += [f"{page} Management Discussion International Business Machines Corporation" if page % 2 == 0
                  else "Management Discussion International Business Machines Corporation", LONG]
    main = _html("Item 7. Management's Discussion and Analysis",
                 "Refer to pages 6 through 38 of the Annual Report, incorporated by reference.",
                 "Item 8. Financial Statements", "See the Annual Report.")
    p = merge_annual_report(parse_filing(main, "10-K"), _html("OVERVIEW", *pages))
    assert len(p.sections["mdna"]) >= 6
    assert not any("International Business Machines Corporation" in x for x in p.sections["mdna"])   # headers dropped


# --- JPM layouts found on real filings (2018-2021 10-Qs, every 10-K) ------------------------------

MDA_PAGE = " ".join(["Net interest income rose on higher rates and loan growth in the consumer businesses."] * 30)
NOTE = " ".join(["The Firm measures these loans at amortized cost, net of the allowance for credit losses."] * 6)


def _overlap(p, a, b):
    return set(p.sections.get(a, [])) & set(p.sections.get(b, []))


def test_a_sentence_mentioning_an_item_is_not_its_heading():
    # JPM 10-Q, 2018-2021: the forward-looking statements paragraph breaks so that one line reads
    # "Item 1A: Risk Factors in ... Form 10-K". Taken as the heading, "risk factors" ran on through
    # the financial statements and glossary; the real Part II Item 1A is two sentences.
    html = _html("Item 1. Financial Statements.", "Item 2. Management\u2019s Discussion and Analysis.",
                 "Consolidated Financial Highlights 3", "Introduction 4", "Executive Overview 5",
                 "Item 3. Quantitative and Qualitative Disclosures About Market Risk. 164",
                 "Item 4. Controls and Procedures. 164", "Part II \u2013 Other information",
                 "Item 1. Legal Proceedings. 164", "Item 1A. Risk Factors. 164", "Item 2. Unregistered Sales. 164",
                 "Consolidated financial highlights", *[MDA_PAGE] * 4,
                 "FORWARD-LOOKING STATEMENTS", "Factors that could cause results to differ are described in Part I,",
                 "Item 1A: Risk Factors in JPMorgan Chase\u2019s 2017 Annual Report on Form 10-K for the year ended "
                 "December 31, 2017.",
                 "Any forward-looking statements made by or on behalf of the Firm speak only as of the date they are made.",
                 "Consolidated statements of income (unaudited)", *[NOTE] * 40,
                 "GLOSSARY OF TERMS AND ACRONYMS", *[NOTE] * 5,
                 "Item 3. Quantitative and Qualitative Disclosures About Market Risk.", "See the Market Risk section.",
                 "Item 4. Controls and Procedures.", "An evaluation was carried out by management.",
                 "Item 1. Legal Proceedings.", "See Note 21.",
                 "Item 1A. Risk Factors.", "For a discussion of certain risk factors, see Part I, Item 1A of the 10-K.",
                 "Item 2. Unregistered Sales of Equity Securities and Use of Proceeds.", "None.")
    p = parse_filing(html, "10-Q")
    assert p.sections["risk_factors"] == ["For a discussion of certain risk factors, see Part I, Item 1A of the 10-K."]
    assert len(p.text("financial_statements")) > 10_000 and len(p.text("mdna")) > 5_000
    assert not _overlap(p, "risk_factors", "financial_statements")


def test_annual_report_after_item_15_with_a_stray_running_header():
    # JPM 10-K: the Items are short cross-references and the annual report follows Item 15. Item 15
    # must not swallow it as "the statements under Item 15" (NVIDIA's layout), and one stray MD&A
    # running header after the notes must not stretch the MD&A over the statements.
    mdna_pages = []
    for _ in range(8):
        mdna_pages += ["Management\u2019s discussion and analysis", MDA_PAGE]
    html = _html("Item 1A. Risk Factors.", *[LONG] * 7,
                 "Item 7. Management\u2019s Discussion and Analysis of Financial Condition and Results of Operations.",
                 "Management\u2019s discussion and analysis appears on pages 46-164.",
                 "Item 8. Financial Statements and Supplementary Data.",
                 "The Consolidated Financial Statements, together with the Notes thereto, appear on pages 166-300.",
                 "Item 9A. Controls and Procedures.", "The internal control framework is described on page 165.",
                 "Item 15. Exhibits, Financial Statement Schedules.", "1 Financial statements",
                 *mdna_pages, "FORWARD-LOOKING STATEMENTS", "Statements in this report may be forward-looking.",
                 "Management\u2019s report on internal control over financial reporting", "Management is responsible.",
                 *["Report of Independent Registered Public Accounting Firm", NOTE] * 4, *[NOTE] * 160,
                 "Management\u2019s discussion and analysis", NOTE,
                 "Glossary of Terms and Acronyms", NOTE)
    p = parse_filing(html, "10-K")
    assert len(p.sections["mdna"]) == 8 and all(x == MDA_PAGE for x in p.sections["mdna"])
    assert MDA_PAGE not in p.sections["financial_statements"]
    assert len(p.text("financial_statements")) > 20_000
    assert not _overlap(p, "mdna", "financial_statements")
