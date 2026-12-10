"""Classify filing changes with an LLM: category, direction, materiality, one-line rationale.

Design choices:
  * The model sees only the changed paragraph (before/after) and the section name. No company
    name, no ticker, no dates. It must judge from the text, not from what it knows about the
    company, which limits look-ahead from the model's training data.
  * Output is forced into a JSON schema and validated with pydantic. Items that come back
    missing or malformed are retried once individually, then logged as failures.
  * PROMPT_VERSION is stored with every label, so changing the prompt never silently mixes
    labels from different prompts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from copilot.analysis.llm import ToolLLM

PROMPT_VERSION = "classify-v5"
MAX_TEXT_CHARS = 2_500
BATCH_SIZE = 8

Category = Literal[
    "risk", "accounting_policy", "customer_concentration", "litigation", "regulatory",
    "segment_reporting", "strategy", "guidance_outlook", "capital_allocation", "liquidity_debt",
    "operations_supply", "boilerplate", "other",
]
Direction = Literal["deterioration", "improvement", "neutral"]

SYSTEM_V3 = """You are an equity research analyst reviewing what changed between two consecutive \
annual (or same-quarter) SEC filings of one company. For each change you see the paragraph \
before and after (one side may be empty if the paragraph was added or deleted) and the \
section it sits in. You are not told the company.

Judge ONLY from the text shown. Do not use outside knowledge about any company or event.

For each change return:
- category: the best-fitting topic. Use these precisely:
    strategy = management describing its aims, positioning or ambitions.
    guidance_outlook = explicit forward-looking financial statements only (guidance, targets,
      expected results). Aspirational wording is strategy, not guidance.
    segment_reporting = changes to how segments or revenue lines are named, grouped or defined.
- direction: from a shareholder's point of view, based on FACTS disclosed, not tone. Promotional,
  aspirational or strategy language written by management is neutral unless it reports a concrete
  fact (a new customer, a lost contract, a new investigation, a missed target). Added risk language
  is usually deterioration; removed risk language can be improvement. Removing a previous claim of
  progress or success is a fact worth noting, not mere editing.
- materiality:
    0 = boilerplate, formatting, capitalization, or rewording with no new information
    1 = routine update an analyst would skim past. Renaming or regrouping a segment or revenue
        line is at least 1, because it affects anyone modeling the company.
    2 = new information an analyst would note in a model or memo
    3 = significant: a new or sharply escalated risk, new customer dependence, material
        litigation or investigation, going-concern language, an accounting policy change, or
        withdrawn/cut guidance
- rationale: one sentence, max 25 words, naming what specifically changed.

Sections like MD&A are rewritten every year. Last year's results, growth rates, dates and events
being deleted and replaced by this year's are ROUTINE: materiality 0, neutral. Deleting last year's
figures is not a withdrawn claim. Judge the new year's figures on what they show: a new figure is
material only if it reveals a meaningful change, such as a margin decline or a sharp acceleration.

Several changes in one request may describe the same underlying event (for example one rename
appearing in several paragraphs). Give them the same category, direction and materiality.

Be conservative: most filing changes are 0 or 1."""


# v4: v3 under-scored real changes (it caught 39% of the changes an analyst rated 2+, though
# everything it did flag was confirmed). The misses fell into three patterns, each addressed below:
# figures that reversed or sharply changed being called "routine MD&A", first-time disclosures
# scored 1, and risk factors whose substance changed being called "rewording". "Be conservative"
# is replaced by an explicit tie-break, because a false flag costs a skim and a miss costs everything.
SYSTEM_V4 = SYSTEM_V3.replace(
    """material only if it reveals a meaningful change, such as a margin decline or a sharp acceleration.""",
    """material only if it reveals a meaningful change. These are at least 2, even inside routine MD&A:
  * a reversal: a line that grew now declines, or one that declined now grows
  * a growth or cost rate moving by about 5 percentage points or more, or its stated driver changing
    (for example cost growth now attributed to a new investment program)
  * a metric, revenue line or disclosure appearing for the first time

In risk factors, separate wording from substance. Swapping synonyms or reordering is 0. Rewording
that changes what the risk IS (a new cause, a new constraint, a new type of threat or counterparty)
is at least 1, and 2 when an analyst would ask management about it.""").replace(
    """Be conservative: most filing changes are 0 or 1.""",
    """Most filing changes are 0 or 1. But an analyst can skim past a false flag, while a missed material
change is never seen. When genuinely torn between two adjacent scores, choose the higher one.""")
assert SYSTEM_V4 != SYSTEM_V3 and SYSTEM_V4.count("at least 2") == 1 and "torn between" in SYSTEM_V4

# v5: added/deleted paragraphs can arrive with a possible counterpart (see diff.COUNTERPART_MIN).
# Without it, a heavily rewritten paragraph looks like a pure deletion, and v4 reported the OpenAI
# partnership disclosure as "no longer disclosed" when it had only been rewritten (dropping Azure
# exclusivity and the right of first refusal, which was the real news).
SYSTEM_V5 = SYSTEM_V4 + """

POSSIBLE COUNTERPART: an added or deleted paragraph may come with a <possible_counterpart>, the most
similar paragraph on the other side of the comparison that automatic matching could not confidently
pair. Read both. If they cover the same topic, treat the change as a REWRITE, not an addition or a
removal: judge what actually changed between the two versions (terms dropped or added, commitments
weakened or strengthened, figures changed). Never say a disclosure was removed, or is new, when the
counterpart shows it continues. If the counterpart is about something else, ignore it."""

# Every prompt ever used stays here, so any version can be re-run on the same changes for comparison.
PROMPTS = {"classify-v3": SYSTEM_V3, "classify-v4": SYSTEM_V4, "classify-v5": SYSTEM_V5}
SYSTEM = PROMPTS[PROMPT_VERSION]

TOOL = {
    "name": "record_classifications",
    "description": "Record one classification per change id.",
    "input_schema": {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "category": {"type": "string", "enum": list(Category.__args__)},
                        "direction": {"type": "string", "enum": list(Direction.__args__)},
                        "materiality": {"type": "integer", "minimum": 0, "maximum": 3},
                        "rationale": {"type": "string"},
                    },
                    "required": ["id", "category", "direction", "materiality", "rationale"],
                },
            }
        },
        "required": ["items"],
    },
}


class ChangeLabel(BaseModel):
    id: str
    category: Category
    direction: Direction
    materiality: int = Field(ge=0, le=3)
    rationale: str = Field(max_length=300)


@dataclass
class ChangeInput:
    """What the classifier needs about one change. Nothing identifying the company."""
    change_id: str
    section: str
    change_type: str
    text_before: str
    text_after: str
    counterpart: str = ""        # for added/deleted: the likely rewritten version, if the diff found one


def _clip(text: str) -> str:
    return text if len(text) <= MAX_TEXT_CHARS else text[:MAX_TEXT_CHARS] + " [...]"


def build_message(batch: list[ChangeInput]) -> str:
    parts = [f"Classify these {len(batch)} changes. Return exactly one item per id.\n"]
    for c in batch:
        parts.append(
            f'<change id="{c.change_id}" section="{c.section}" type="{c.change_type}">\n'
            f"<before>{_clip(c.text_before)}</before>\n<after>{_clip(c.text_after)}</after>\n"
            + (f"<possible_counterpart>{_clip(c.counterpart)}</possible_counterpart>\n" if c.counterpart else "")
            + "</change>"
        )
    return "\n".join(parts)


def estimate_tokens(changes: list[ChangeInput]) -> int:
    """Rough input-token estimate (about 4 characters per token) before spending anything."""
    per_batch_overhead = (len(SYSTEM) + 800) // 4
    text = sum(min(len(c.text_before), MAX_TEXT_CHARS) + min(len(c.text_after), MAX_TEXT_CHARS)
               + min(len(c.counterpart), MAX_TEXT_CHARS) + 120 for c in changes) // 4
    n_batches = -(-len(changes) // BATCH_SIZE)
    return text + n_batches * per_batch_overhead


def _parse(raw: dict, wanted: set[str]) -> tuple[dict[str, ChangeLabel], list[str]]:
    labels, errors = {}, []
    for item in raw.get("items", []) if isinstance(raw, dict) else []:
        try:
            label = ChangeLabel.model_validate(item)
        except ValidationError as e:
            errors.append(f"{item.get('id', '?')}: {e.errors()[0]['msg']}")
            continue
        if label.id in wanted:
            labels[label.id] = label
    return labels, errors


def classify(changes: list[ChangeInput], llm: ToolLLM, batch_size: int = BATCH_SIZE, system: str = SYSTEM):
    """Returns (labels by change_id, failures as {change_id: reason})."""
    labels: dict[str, ChangeLabel] = {}
    failures: dict[str, str] = {}
    for start in range(0, len(changes), batch_size):
        batch = changes[start:start + batch_size]
        wanted = {c.change_id for c in batch}
        got, errors = _parse(llm.call_tool(system, build_message(batch), TOOL), wanted)
        labels.update(got)
        # Retry anything missing or malformed, one at a time.
        for c in batch:
            if c.change_id in labels:
                continue
            got1, err1 = _parse(llm.call_tool(system, build_message([c]), TOOL), {c.change_id})
            if c.change_id in got1:
                labels[c.change_id] = got1[c.change_id]
            else:
                failures[c.change_id] = "; ".join(err1 or errors) or "no label returned"
    return labels, failures
