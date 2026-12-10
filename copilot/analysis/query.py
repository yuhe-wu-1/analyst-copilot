"""Understand a question once, as a structure every later step shares.

    Query(companies, topic, metrics, time, comparison, kind, problem)

Built from the existing parsers (time phrases, change words, metric words, query words), not new
ones. It's shown back to the user ("I understood: ..."), so a misreading is visible before the
answer, and its `kind` picks which evidence to gather:

    lookup             "What do they say about AI risk?"           passages
    metric             "What was gross margin in Q3 fiscal 2025?"  passages + the metric's values
    metric_change      "How did gross margin move since FY2023?"   + the calculated changes
    disclosure_change  "How has the AI risk disclosure changed?"   + detected filing changes

`problem` is set when a question breaks the rules (a change question without a period, an event
instead of a date), with what to add.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from copilot.analysis.change_evidence import METRIC_WORDS, metrics_in
from copilot.analysis.periods import parse_time
from copilot.analysis.rag import TEMPORAL_RE, query_parts, span_problem

_YOY = re.compile(r"year[- ](?:over|on)[- ]year|\byoy\b|\by/y\b|(?:a|one) year (?:ago|earlier)|same (?:quarter|period) last year", re.I)
_SEQ = re.compile(r"quarter[- ](?:over|on)[- ]quarter|\bqoq\b|\bq/q\b|sequential", re.I)
_START_END = re.compile(r"\bfrom\b.+\bto\b|\bbetween\b.+\band\b|\bcompared? (?:to|with)\b|\bvs\.?\b|\bversus\b", re.I)
_CHANGE_WORDS = {"change", "chang", "trend", "move", "moved", "evolve", "evolv", "shift", "grow", "grown"}


@dataclass
class Query:
    question: str
    companies: list[str]
    topic: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    time: list[str] = field(default_factory=list)
    comparison: str = "none"
    kind: str = "lookup"
    problem: str = ""

    @property
    def is_change(self) -> bool:
        return self.kind in ("metric_change", "disclosure_change")

    def describe(self) -> str:
        parts = [", ".join(self.companies) or "the loaded companies"]
        if self.metrics:
            parts.append("metric: " + ", ".join(m.replace("_", " ") for m in self.metrics))
        elif self.topic:
            parts.append("topic: " + " ".join(self.topic))
        parts.append("period: " + (" and ".join(self.time) if self.time else "the latest filings"))
        if self.comparison != "none":
            parts.append({"trend": "how it changed over the period", "start_end": "start versus end",
                          "yoy": "year over year", "sequential": "quarter over quarter"}[self.comparison])
        return "I understood: " + " · ".join(parts)


def understand(question: str, companies: list[str] | None = None) -> Query:
    parsed = parse_time(question)
    metrics = metrics_in(question)
    change = bool(TEMPORAL_RE.search(question)) or parsed.spread or bool(parsed.event)
    own, _, _ = query_parts(question)
    metric_text = " ".join(p for p, _ in METRIC_WORDS if re.search(p, question, re.I))
    topic = [w for w in own if w not in _CHANGE_WORDS and not re.search(rf"\b{re.escape(w)}", metric_text)]
    if _YOY.search(question):
        comparison = "yoy"
    elif _SEQ.search(question):
        comparison = "sequential"
    elif change and (len(parsed.refs) > 1 or _START_END.search(question)):
        comparison = "start_end"
    elif change:
        comparison = "trend"
    else:
        comparison = "none"
    kind = ("metric_change" if metrics and change else "metric" if metrics
            else "disclosure_change" if change else "lookup")
    return Query(question, [c.upper() for c in (companies or [])], topic, metrics,
                 [r.describe() for r in parsed.refs], comparison, kind, span_problem(question))
