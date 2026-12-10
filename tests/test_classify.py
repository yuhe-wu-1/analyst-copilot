from copilot.analysis.classify import ChangeInput, build_message, classify, estimate_tokens
from copilot.analysis.llm import Usage


def ci(i, before="old text about suppliers", after="new text about a single supplier"):
    return ChangeInput(f"id{i}", "risk_factors", "modified", before, after)


def item(cid, mat=2):
    return {"id": cid, "category": "operations_supply", "direction": "deterioration",
            "materiality": mat, "rationale": "Supplier dependence narrowed to one vendor."}


class FakeLLM:
    """Scripted responses; records every call."""
    def __init__(self, responder):
        self.responder, self.calls, self.usage = responder, [], Usage()

    def call_tool(self, system, user, tool):
        self.calls.append(user)
        return self.responder(user)


def ids_in(user):
    import re
    return re.findall(r'<change id="([^"]+)"', user)


def test_batches_and_labels_everything():
    llm = FakeLLM(lambda u: {"items": [item(i) for i in ids_in(u)]})
    labels, failures = classify([ci(i) for i in range(10)], llm, batch_size=4)
    assert len(labels) == 10 and not failures
    assert len(llm.calls) == 3


def test_missing_item_is_retried_individually():
    def responder(u):
        ids = ids_in(u)
        return {"items": [item(i) for i in ids if not (i == "id1" and len(ids) > 1)]}
    llm = FakeLLM(responder)
    labels, failures = classify([ci(i) for i in range(3)], llm, batch_size=3)
    assert set(labels) == {"id0", "id1", "id2"}
    assert len(llm.calls) == 2


def test_invalid_output_becomes_failure_not_crash():
    llm = FakeLLM(lambda u: {"items": [dict(item(i), materiality=7) for i in ids_in(u)]})
    labels, failures = classify([ci(0)], llm)
    assert not labels and "id0" in failures


def test_unknown_category_rejected():
    llm = FakeLLM(lambda u: {"items": [dict(item(i), category="vibes") for i in ids_in(u)]})
    labels, failures = classify([ci(0)], llm)
    assert not labels and failures


def test_message_contains_no_company_identity_and_clips_long_text():
    msg = build_message([ci(0, before="x" * 10_000)])
    assert "[...]" in msg and len(msg) < 6_000
    assert "ticker" not in msg.lower()


def test_estimate_tokens_is_positive_and_scales():
    small = estimate_tokens([ci(0)])
    big = estimate_tokens([ci(i) for i in range(40)])
    assert 0 < small < big


def test_every_prompt_version_is_kept_and_v4_keeps_v3_rules():
    from copilot.analysis import classify as clf
    assert clf.PROMPT_VERSION in clf.PROMPTS and "classify-v3" in clf.PROMPTS
    v3, v4 = clf.PROMPTS["classify-v3"], clf.PROMPTS["classify-v4"]
    assert "Be conservative" in v3 and "Be conservative" not in v4
    for rule in ("ROUTINE: materiality 0", "Judge ONLY from the text shown", "same category, direction"):
        assert rule in v4                                    # v4 only adds; nothing from v3 was dropped


def test_classify_sends_the_requested_prompt():
    seen = []
    llm = FakeLLM(lambda u: {"items": [item(i) for i in ids_in(u)]})
    llm.call_tool = lambda system, user, tool: (seen.append(system), {"items": [item(i) for i in ids_in(user)]})[1]
    classify([ci(1)], llm, system="CUSTOM PROMPT")
    assert seen == ["CUSTOM PROMPT"]


def test_counterpart_reaches_the_classifier_and_v5_explains_it():
    from copilot.analysis import classify as clf
    msg = clf.build_message([clf.ChangeInput("x1", "mdna", "deleted", "Old partnership text.", "",
                                             "Rewritten partnership text.")])
    assert "<possible_counterpart>Rewritten partnership text.</possible_counterpart>" in msg
    plain = clf.build_message([clf.ChangeInput("x2", "mdna", "deleted", "Old text.", "")])
    assert "possible_counterpart" not in plain                 # only when the diff found one
    assert clf.PROMPT_VERSION == "classify-v5" and clf.PROMPTS["classify-v5"].startswith(clf.PROMPTS["classify-v4"])
    assert "Never say a disclosure was removed" in clf.PROMPTS["classify-v5"]
