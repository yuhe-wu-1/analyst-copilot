from scripts.check_company import Report
from scripts.coverage import classify, load_companies, summarize


def test_companies_file_is_valid_and_new():
    groups = load_companies()
    tickers = [t for v in groups.values() for t in v]
    assert len(tickers) == len(set(tickers)) >= 40
    assert not {"AAPL", "MSFT", "JPM", "WMT", "NVDA", "JNJ", "INTC"} & set(tickers)   # never used for tuning
    assert set(load_companies(only=["insur"])) == {"Insurers"}


def test_summary_groups_failures_by_cause():
    def rep(t, rows):
        r = Report(t)
        for status, check in rows:
            r.add("parsing", status, check)
        return r
    a = classify(rep("AAA", [("PASS", "x"), ("FAIL", "required sections have real content")]))
    b = classify(rep("BBB", [("FAIL", "required sections have real content"), ("WARN", "w")]))
    c = classify(rep("CCC", [("PASS", "x"), ("WARN", "w")]))
    assert a[0] == "FAIL" and c[0] == "OK"                    # warnings alone are OK
    results = {t: {"industry": "Tech", "status": s, "fails": f, "warns": w, "error": ""}
               for t, (s, f, w) in zip(["AAA", "BBB", "CCC"], [a, b, c])}
    results["DDD"] = {"industry": "REITs", "status": "ERROR", "fails": [], "warns": [], "error": "no CIK"}
    text = summarize(results)
    assert "**1 of 4 companies OK**" in text
    assert "| required sections have real content | 2: AAA, BBB |" in text
    assert "**DDD**: no CIK" in text
