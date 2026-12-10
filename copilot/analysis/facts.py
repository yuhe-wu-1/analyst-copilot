"""The fact sheet: every number the brief may use, each with an ID, a display string and a source.

The writer sees only this sheet and must cite fact IDs. The verifier later checks every number
in the brief against the facts cited next to it. So a fact's `display` string is the contract:
it is exactly what the writer copies and what the verifier matches.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def fmt_money(v: float) -> str:
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e12:
        return f"{sign}${a / 1e12:.2f}tn"
    if a >= 1e9:
        return f"{sign}${a / 1e9:.1f}bn"
    return f"{sign}${a / 1e6:.0f}m"


def fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def fmt_pp(v: float) -> str:
    return f"{v * 100:+.1f} percentage points"


def fmt_x(v: float) -> str:
    return f"{v:.1f}x"


def fmt_price(v: float) -> str:
    return f"${v:,.2f}"


def fmt_days(v: float) -> str:
    return f"{v:.0f} days"


@dataclass
class Fact:
    id: str
    group: str
    label: str
    display: str
    source: str
    value: float | None = None
    # Filing-change facts only: what kind of change, and (for added/deleted) a similar paragraph
    # found on the other side, i.e. evidence the change may be a rewrite rather than an addition or
    # removal. The verifier uses these to check claims like "X was removed" that contain no numbers.
    change_type: str | None = None
    rewrite_evidence: str = ""


@dataclass
class FactSheet:
    ticker: str
    as_of: str
    facts: list[Fact] = field(default_factory=list)
    _n: dict = field(default_factory=lambda: {"F": 0, "C": 0, "R": 0})

    def add(self, group: str, label: str, value, fmt, source: str) -> str | None:
        """Add a numeric fact. Silently skips missing or non-finite values."""
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return None
        self._n["F"] += 1
        fid = f"F{self._n['F']}"
        self.facts.append(Fact(fid, group, label, fmt(value), source, float(value)))
        return fid

    def add_text(self, group: str, label: str, text: str, source: str,
                 change_type: str | None = None, rewrite_evidence: str = "") -> str:
        """A qualitative fact, e.g. a material filing change."""
        self._n["C"] += 1
        fid = f"C{self._n['C']}"
        self.facts.append(Fact(fid, group, label, text, source, None, change_type, rewrite_evidence))
        return fid

    def add_passage(self, label: str, text: str, source: str) -> str:
        """A retrieved filing passage, cited as R1, R2, ..."""
        self._n["R"] += 1
        fid = f"R{self._n['R']}"
        self.facts.append(Fact(fid, "Filing passages", label, text, source))
        return fid

    def copy_in(self, f: Fact, group: str | None = None) -> str:
        """Add a fact from another sheet under a new ID in this one (F for numbers, C for text)."""
        prefix = "F" if f.value is not None else "C"
        self._n[prefix] += 1
        fid = f"{prefix}{self._n[prefix]}"
        self.facts.append(Fact(fid, group or f.group, f.label, f.display, f.source, f.value,
                               f.change_type, f.rewrite_evidence))
        return fid

    def get(self, fid: str) -> Fact | None:
        return next((f for f in self.facts if f.id == fid), None)

    def to_prompt(self) -> str:
        lines, group = [f"FACT SHEET: {self.ticker}, as of {self.as_of}"], None
        for f in self.facts:
            if f.group != group:
                group = f.group
                lines.append(f"\n## {group}")
            lines.append(f"[{f.id}] {f.label}: {f.display}")
        return "\n".join(lines)
