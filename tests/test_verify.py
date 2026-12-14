import pytest

from copilot.analysis.facts import FactSheet, fmt_days, fmt_money, fmt_pct, fmt_pp, fmt_price, fmt_x
from copilot.analysis.verify import appendix, check_sentence, parse_numbers, verify


@pytest.fixture
def sheet():
    s = FactSheet("MSFT", "2026-09-26")
    s.add("Perf", "Revenue, TTM", 331.8e9, fmt_money, "XBRL")          # F1
    s.add("Perf", "Revenue growth YoY", 0.177, fmt_pct, "computed")     # F2
    s.add("Perf", "Gross margin change YoY", -0.012, fmt_pp, "computed")  # F3
    s.add("Val", "P/E, TTM", 31.24, fmt_x, "computed")                  # F4
    s.add("Val", "Share price", 512.34, fmt_price, "prices")            # F5
    s.add("WC", "DSO", 82.3, fmt_days, "computed")                      # F6
    s.add("Val", "Net debt", -36.5e9, fmt_money, "computed")            # F7
    s.add_text("Changes", "risk_factors, added", "New risk on asset impairment", "10-K")  # C1
    return s


def test_exact_and_rounded_numbers_pass(sheet):
    assert check_sentence("Revenue reached $331.8bn over the last year [F1].", sheet) is None
    assert check_sentence("Revenue grew 18% [F2], about $332 billion in total [F1].", sheet) is None
    assert check_sentence("It trades at 31x earnings [F4].", sheet) is None


def test_wrong_number_fails(sheet):
    reason = check_sentence("Revenue grew 17.2% [F2].", sheet)
    assert reason and "17.2%" in reason


def test_number_must_match_the_fact_actually_cited(sheet):
    # 31.2x is a real fact (F4), but this sentence cites F2
    assert check_sentence("The P/E is 31.2x [F2].", sheet)


def test_uncited_number_and_unknown_fact_fail(sheet):
    assert check_sentence("Revenue grew 17.7%.", sheet) == "number without a citation"
    assert "unknown" in check_sentence("Margins improved [F99].", sheet)


def test_things_that_are_not_claims_are_ignored(sheet):
    ok = "In its fiscal 2026 10-K filed July 29, 2026, the company added a risk about impairment [C1]."
    assert check_sentence(ok, sheet) is None
    assert check_sentence("Three of five peers grew faster [C1].", sheet) is None
    assert check_sentence("Ranked 2 of 6 peers on margin.", sheet) is None


def test_signs_and_units(sheet):
    assert check_sentence("Gross margin fell 1.2 percentage points [F3].", sheet) is None
    assert check_sentence("Gross margin fell 120bp [F3].", sheet) is None
    assert check_sentence("It holds net cash of $36.5bn [F7].", sheet) is None
    assert check_sentence("Shares closed at $512.34 [F5], with DSO at 82 days [F6].", sheet) is None
    assert check_sentence("Revenue growth was -17.7% [F2].", sheet)      # explicit minus vs a positive fact


def test_verify_removes_failing_sentences_and_keeps_structure(sheet):
    md = ("# Brief\n\n## Performance\n"
          "Revenue reached $331.8bn [F1]. Growth was 25% [F2]. Momentum is strong.\n"
          "- P/E of 31.2x [F4].\n- Margin was 99% [F2].\n")
    cleaned, rep = verify(md, sheet)
    assert "25%" not in cleaned and "99%" not in cleaned
    assert "Revenue reached $331.8bn [F1]. Momentum is strong." in cleaned
    assert "- P/E of 31.2x [F4]." in cleaned
    assert "## Performance" in cleaned
    assert len(rep.removed) == 2
    app = appendix(sheet, rep)
    assert "| F1 | Revenue, TTM | $331.8bn | XBRL |" in app and "Removed by the verifier" in app


def test_parse_numbers_units():
    kinds = [n.kind for n in parse_numbers("$1.2tn, 45%, 3.5x, 90 days, $12.50, 2.5 percentage points, 12,345")]
    assert kinds == ["money", "pct", "mult", "days", "usd", "pp", "plain"]


def test_short_billion_suffix_matches_spelled_out_text():
    from copilot.analysis.verify import _matches
    src = parse_numbers("net gains on OpenAI investments of $5.0 billion compared with net losses of $3.6 billion")
    for n in parse_numbers("$5.0B net gains, swinging from $3.6B losses"):
        assert n.kind == "money" and _matches(n, src)


def test_numbers_in_fact_labels_count(sheet):
    sheet.add("DCF", "Implied growth at an 8% discount rate", 0.159, fmt_pct, "computed")   # F8
    sheet.add("Mkt", "Share price return, 12 months", 0.02, fmt_pct, "prices")             # F9
    assert check_sentence("At an 8% discount rate the implied growth is 15.9% [F8].", sheet) is None
    assert check_sentence("Over 12 months the shares returned 2.0% [F9].", sheet) is None


# --- Removal / novelty claims about filing changes -----------------------------------------------

@pytest.fixture
def change_sheet():
    s = FactSheet("MSFT", "2026-09-26")
    s.add_text("Changes", "mdna, deleted", "Removal of the OpenAI partnership disclosure.", "filing change a",
               change_type="deleted", rewrite_evidence="We have a long-term strategic partnership with OpenAI...")  # C1
    s.add_text("Changes", "mdna, added", "New goodwill impairment risk.", "filing change b",
               change_type="added", rewrite_evidence="If our goodwill becomes impaired, we may record a charge.")  # C2
    s.add_text("Changes", "mdna, deleted", "Removed the legacy licensing paragraph.", "filing change c",
               change_type="deleted")                                                                           # C3
    s.add("Perf", "Revenue growth YoY", 0.177, fmt_pct, "computed")                                            # F1
    return s


def test_removal_claim_about_a_possible_rewrite_is_flagged_not_removed(change_sheet):
    text, rep = verify("The OpenAI partnership disclosure was removed [C1].\n", change_sheet)
    assert not rep.removed and len(rep.flagged) == 1
    assert "flagged" in text and "OpenAI partnership disclosure was removed" in text   # kept, marked inline
    assert "strategic partnership with OpenAI" in rep.flagged[0][1]                     # evidence quoted
    assert "Flagged by the verifier" in appendix(change_sheet, rep)


def test_describing_it_as_a_rewrite_is_not_flagged(change_sheet):
    _, rep = verify("The partnership description was rewritten and no longer mentions exclusivity [C1].\n",
                    change_sheet)
    assert not rep.flagged


def test_novelty_claim_flagged_only_for_added_changes_with_evidence(change_sheet):
    assert len(verify("A new goodwill impairment risk appears [C2].\n", change_sheet)[1].flagged) == 1
    assert not verify("The licensing paragraph was removed [C3].\n", change_sheet)[1].flagged   # no evidence
    assert not verify("Growth was strong at 17.7% [F1].\n", change_sheet)[1].flagged            # not a change fact


def test_number_errors_still_remove_the_sentence_even_with_a_claim(change_sheet):
    _, rep = verify("Growth of 25% came as the disclosure was removed [F1, C1].\n", change_sheet)
    assert len(rep.removed) == 1 and not rep.flagged


def test_month_year_dates_are_not_read_as_numbers():
    nums = [n.text for n in parse_numbers("Funded $11.8 billion (March 2026) and $11.9 billion (June 2026) [F1].")]
    assert nums == ["$11.8 billion", "$11.9 billion"]
    assert [n.text for n in parse_numbers("On March 31, 2026 revenue was $5.0bn [F1].")] == ["$5.0bn"]


def test_comparisons_in_words_are_flagged_unless_quoted_from_a_fact():
    s = FactSheet("X", "2026-01-01")
    s.add("H", "capex Q1", 19.4e9, fmt_money, "x")                                       # F1
    s.add("H", "capex Q4", 35.8e9, fmt_money, "x")                                       # F2
    s.add_passage("10-K mdna", "Cloud revenue doubled as customers migrated.", "filing")  # R1
    _, rep = verify("Capex roughly doubled over the year [F1, F2].\n", s)
    assert len(rep.flagged) == 1 and "doubled" in rep.flagged[0][1]
    _, rep = verify("Management says cloud revenue doubled [R1].\n", s)        # quoting the filing: fine
    assert not rep.flagged
    _, rep = verify("Capex rose in the first half of the year [F1, F2].\n", s)  # 'half' isn't a calculation
    assert not rep.flagged


# --- Fixes from the first real agent evaluation (10 of 14 removals were verifier bugs) ----------

def test_range_citations_are_expanded():
    from copilot.analysis.verify import cited_ids
    assert cited_ids("[F25-F27]") == ["F25", "F26", "F27"]
    assert cited_ids("[F17\u2013F19, R3]") == ["F17", "F18", "F19", "R3"]     # en dash too
    assert cited_ids("[F40-C10]") == ["F40", "C10"]                           # mixed: just the ends
    s = FactSheet("X", "d")
    for v in (0.012, 0.009):
        s.add("H", "gross margin change", v, fmt_pp, "x")                     # F1, F2
    assert check_sentence("Gross margin rose 1.2 and 0.9 points [F1-F2].", s) is None


def test_a_unit_written_once_applies_to_the_whole_list():
    nums = parse_numbers("up 1.1, 1.0, 0.5, and 0.2 percentage points")
    assert [n.kind for n in nums] == ["pp"] * 4
    assert [n.kind for n in parse_numbers("in the 12-18% range")] == ["pct", "pct"]
    assert [(n.text, n.kind) for n in parse_numbers("Revenue was 245 in 2024 and grew 15%")] == \
        [("245", "plain"), ("15%", "pct")]                                   # unrelated numbers untouched


def test_signs_ranges_and_decades():
    assert [(n.value, n.negative) for n in parse_numbers("from +0.2 to +2.3 percentage points")] == \
        [(0.2, False), (2.3, False)]
    assert [n.negative for n in parse_numbers("versus 44.9%-48.9% over the year")] == [False, False]
    assert parse_numbers("held in the mid-20s") == []
    assert [n.negative for n in parse_numbers("fell (-2.1%) to -1.4 points")] == [True, True]


def test_abbreviations_do_not_end_sentences():
    from copilot.analysis.verify import _split_sentences
    text = "It flagged a Section 232 investigation by the U.S. Department of Commerce [R2]. Then more."
    assert _split_sentences(text) == ["It flagged a Section 232 investigation by the U.S. Department of Commerce [R2].",
                                      "Then more."]


def test_abbreviated_and_hyphenated_units():
    assert [(n.text, n.kind) for n in parse_numbers("gross margin of 50.1% (+3.6 pts YoY)")] == \
        [("50.1%", "pct"), ("+3.6 pts", "pp")]
    assert [n.kind for n in parse_numbers("including a 53-point net impact")] == ["pp"]
    assert [n.kind for n in parse_numbers("a 10-day delay and a $3.5-billion charge")] == ["days", "money"]
    assert [n.kind for n in parse_numbers("in the 12-18% range")] == ["pct", "pct"]   # still a range
    s = FactSheet("X", "d")
    s.add_passage("10-Q", "Xbox revenue increased 61% driven by 53 points of net impact.", "f")   # R1
    assert check_sentence("Xbox grew 61%, including a 53-point impact [R1].", s) is None


def test_quarter_labels_are_dates_and_years_never_take_a_unit():
    nums = [n.text for n in parse_numbers("-$821m (Q1'25), -$2.9bn (Q2'25) and $683m in Q3/Q4'25, Q2 2026, FY25")]
    assert nums == ["-$821m", "-$2.9bn", "$683m"]
    assert [(n.text, n.kind) for n in parse_numbers("from -$3.2bn in early-to-mid 2025 to $683m")] == \
        [("-$3.2bn", "money"), ("$683m", "money")]



def test_index_names_with_numbers_are_not_figures():
    """Regression: "27.1% for the S&P 500 [F4], 37.4% for..." read the 500 as 500%, and the
    sentence was removed although every figure was right."""
    from copilot.analysis.verify import parse_numbers
    got = [(n.kind, n.value) for n in parse_numbers("27.1% for the S&P 500, 37.4% for the Russell 2000 and the FTSE 100")]
    assert got == [("pct", 27.1), ("pct", 37.4)]


def test_sentences_split_before_a_digit_after_a_citation():
    from copilot.analysis.verify import _split_sentences
    assert _split_sentences("The VIX is 23.25 [F1]. 30-day volatility is 27% [F2].") == [
        "The VIX is 23.25 [F1].", "30-day volatility is 27% [F2]."]
    assert len(_split_sentences("Revenue rose 4.5% in the U.S. 5 segments grew.")) == 1
