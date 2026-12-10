from datetime import date, datetime

from copilot.analysis.diff import comparable_prior, cosine_similarity, diff_section, skeleton

UNCHANGED = "We compete in markets characterized by rapid technological change and frequent product introductions."
NUMBERS_OLD = "Revenue increased $14.1 billion or 20% in fiscal year 2025 driven by cloud growth."
NUMBERS_NEW = "Revenue increased $19.8 billion or 23% in fiscal year 2026 driven by cloud growth."
MOD_OLD = "We depend on a limited number of suppliers for certain components used in our devices."
MOD_NEW = "We depend on a single supplier for certain advanced chips used in our datacenter devices."
DELETED = "Our results may be affected by the ongoing effects of the pandemic on global supply chains."
ADDED = "We are subject to an investigation by a foreign competition authority regarding bundling practices."
MOVED = "Our stock price may fluctuate significantly for reasons unrelated to our operating performance."


def by_type(changes):
    out = {}
    for c in changes:
        out.setdefault(c.change_type, []).append(c)
    return out


def test_change_types():
    old = [UNCHANGED, NUMBERS_OLD, MOVED, MOD_OLD, DELETED]
    new = [UNCHANGED, NUMBERS_NEW, MOD_NEW, ADDED, MOVED]
    t = by_type(diff_section(old, new, "risk_factors"))
    assert [c.text_after for c in t["numbers_only"]] == [NUMBERS_NEW]
    assert [c.text_after for c in t["modified"]] == [MOD_NEW]
    assert [c.text_after for c in t["added"]] == [ADDED]
    assert [c.text_before for c in t["deleted"]] == [DELETED]
    assert "moved" not in t   # MOVED anchors the alignment here; the edit is still paired correctly


def test_moved_paragraph_detected():
    old = [MOVED, UNCHANGED, MOD_OLD, DELETED]
    new = [UNCHANGED, MOD_OLD, DELETED, MOVED]
    t = by_type(diff_section(old, new, "x"))
    assert set(t) == {"moved"} and t["moved"][0].text_after == MOVED


def test_only_substantive_changes_go_to_llm():
    old = [UNCHANGED, NUMBERS_OLD, MOVED, MOD_OLD, DELETED]
    new = [UNCHANGED, NUMBERS_NEW, MOD_NEW, ADDED, MOVED]
    eligible = {c.change_type for c in diff_section(old, new, "x") if c.llm_eligible}
    assert eligible == {"modified", "added", "deleted"}


def test_short_lines_not_sent_to_llm():
    changes = diff_section(["Satya Nadella"], ["Satya Nadella", "Amy E. Hood"], "mdna")
    assert changes and not any(c.llm_eligible for c in changes)


def test_identical_sections_have_no_changes_and_cosine_one():
    paras = [UNCHANGED, MOD_OLD]
    assert diff_section(paras, list(paras), "x") == []
    assert abs(cosine_similarity(paras, paras) - 1.0) < 1e-9
    assert abs(cosine_similarity([NUMBERS_OLD], [NUMBERS_NEW]) - 1.0) < 1e-9  # numbers ignored
    assert cosine_similarity([UNCHANGED], [ADDED]) < 0.5


def test_skeleton_masks_amounts_and_years():
    assert skeleton("Up $1,234.5 million (12%) in 2026") == skeleton("Up $9 million (3%) in 2025")


def test_change_ids_are_stable():
    a = diff_section([MOD_OLD], [MOD_NEW], "x")[0].change_id("new", "old")
    b = diff_section([MOD_OLD], [MOD_NEW], "x")[0].change_id("new", "old")
    assert a == b and len(a) == 16


def f(acc, form, rd, accepted):
    return {"accession_no": acc, "form": form, "report_date": rd, "accepted_at_utc": accepted}


def test_comparable_prior_same_quarter_last_year():
    filings = [
        f("q3_24", "10-Q", date(2024, 6, 29), datetime(2024, 8, 2)),
        f("k_24", "10-K", date(2024, 9, 28), datetime(2024, 11, 1)),
        f("q1_25", "10-Q", date(2024, 12, 28), datetime(2025, 1, 31)),
        f("q3_25", "10-Q", date(2025, 6, 28), datetime(2025, 8, 1)),
        f("k_25", "10-K", date(2025, 9, 27), datetime(2025, 10, 31)),
    ]
    assert comparable_prior(filings, filings[3])["accession_no"] == "q3_24"
    assert comparable_prior(filings, filings[4])["accession_no"] == "k_24"
    assert comparable_prior(filings, filings[0]) is None


def test_punctuation_only_edits_are_formatting_not_sent_to_llm():
    old = ["Azure faces diverse competition from cloud service providers and open source offerings.",
           "Build the platform for digital workloads including hybrid consistency and developer productivity."]
    new = ["Azure faces diverse competition from cloud service providers and open-source offerings.",
           "Build the platform for digital workloads, including hybrid consistency and developer productivity."]
    changes = diff_section(old, new, "business")
    assert [c.change_type for c in changes] == ["formatting", "formatting"]
    assert not any(c.llm_eligible for c in changes)


def test_one_word_change_is_still_a_real_edit():
    changes = diff_section(["Demand may decline if customers delay purchases of our devices."],
                           ["Demand will decline if customers delay purchases of our devices."], "risk_factors")
    assert changes[0].change_type == "modified" and changes[0].llm_eligible


def test_word_order_only_edit_is_formatting():
    changes = diff_section(["Continuing to bring to market compelling cloud-based services and products to customers."],
                           ["Continuing to bring to market compelling cloud-based products and services to customers."], "x")
    assert changes[0].change_type == "formatting" and not changes[0].llm_eligible


# --- Number stripping and the rewrite pass --------------------------------------------------------

def test_number_stripping_keeps_the_next_word_separate():
    from copilot.analysis.diff import _words, skeleton
    assert _words(skeleton("In April 2026, we extended it")) == ["in", "april", "#", "we", "extended", "it"]
    assert _words(skeleton("rose $13.1 billion or 23%")) == ["rose", "#", "billion", "or", "#"]


FILLER = [f"Filler paragraph {i} about routine matters, quarterly operations, controls and procedures review."
          for i in range(8)]
OLD_P = ("Microsoft and OpenAI maintain a long-term strategic partnership originally established in 2019. "
         "Microsoft is a major investor in OpenAI, and the companies have reciprocal revenue-sharing "
         "arrangements. The OpenAI API is exclusive to Azure. We also have a right of first refusal.")
NEW_P = ("We have a long-term strategic partnership with OpenAI which was originally established in 2019. "
         "In October 2025, we extended this partnership to advance artificial intelligence responsibly. "
         "Microsoft is a major investor in OpenAI and will continue to receive revenue-sharing payments.")


def test_ambiguous_rewrite_stays_unpaired_but_carries_its_counterpart():
    from copilot.analysis.diff import diff_section, paragraph_similarity
    assert paragraph_similarity(OLD_P, NEW_P) < 0.5            # the first pass can't pair it
    ch = {c.change_type: c for c in diff_section(FILLER + [OLD_P], FILLER + [NEW_P], "mdna")}
    assert set(ch) == {"deleted", "added"}                      # not confidently a rewrite...
    assert ch["deleted"].counterpart == NEW_P and ch["added"].counterpart == OLD_P   # ...so the AI decides


def test_confident_heavy_rewrite_is_paired_as_modified():
    from copilot.analysis.diff import diff_section, paragraph_similarity
    old = ("Laws and regulations relating to the handling of personal data may impede adoption of our "
           "cloud services, result in fines, litigation and reputational damage across jurisdictions.")
    new = ("Handling of personal data: across jurisdictions, adoption of our cloud services may be impeded, "
           "and litigation, reputational damage and fines may result from laws and regulations.")
    assert paragraph_similarity(old, new) < 0.5
    ch = diff_section(FILLER + [old], FILLER + [new], "risk_factors")
    assert [c.change_type for c in ch] == ["modified"] and ch[0].counterpart == ""


def test_template_lookalike_is_neither_paired_nor_offered_when_a_better_match_exists():
    from copilot.analysis.diff import diff_section
    old = ["Europe net sales increased due to higher net sales of iPhone and Services in the region.",
           "Greater China net sales decreased due to lower net sales of iPhone amid competition locally."]
    new = ["Greater China net sales decreased due to lower net sales of iPhone and weaker demand in mainland markets.",
           "Rest of Asia Pacific net sales increased because of Mac demand from enterprise buyers."]
    changes = diff_section(FILLER + old, FILLER + new, "mdna")
    europe = [c for c in changes if c.text_before.startswith("Europe")][0]
    assert europe.change_type == "deleted" and "Greater China" not in europe.counterpart
