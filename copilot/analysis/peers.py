"""Peer comparison. Peer groups are chosen by you in peers.json: that's how analysts work, and a
hand-picked group beats an automatic one that pairs a chipmaker with a bank."""
from __future__ import annotations

import json

import pandas as pd

from copilot import config

PEERS_FILE = config.ROOT / "peers.json"
COMPARE = [  # (metric, higher_is_better)
    ("revenue_growth_yoy", True), ("gross_margin", True), ("operating_margin", True),
    ("fcf_margin_ttm", True), ("roe_ttm", True), ("net_debt_to_ebitda", False),
    ("pe_ttm", None), ("ev_ebitda_ttm", None), ("fcf_yield_ttm", None),
]


def load_peers(ticker: str, path=PEERS_FILE) -> list[str]:
    try:
        data = json.loads(open(path).read())
    except FileNotFoundError:
        return []
    return [t.upper() for t in data.get(ticker.upper(), [])]


def peer_table(rows: dict[str, dict]) -> pd.DataFrame:
    """rows: {ticker: {metric: value}} -> one row per company, one column per compared metric."""
    df = pd.DataFrame.from_dict(rows, orient="index")
    for m, _ in COMPARE:
        if m not in df.columns:
            df[m] = float("nan")
    return df[[m for m, _ in COMPARE]]


def subject_position(table: pd.DataFrame, subject: str) -> dict[str, dict]:
    """For each metric: the subject's value, the peer median (excluding the subject), and its rank."""
    out = {}
    peers = table.drop(index=subject, errors="ignore")
    for metric, higher_better in COMPARE:
        col = table[metric].dropna()
        if subject not in col.index or len(col) < 3:
            continue
        v = col[subject]
        asc = higher_better is False             # rank 1 = best (or highest, when neither is better)
        rank = int(col.rank(ascending=asc, method="min")[subject])
        out[metric] = {"value": float(v), "peer_median": float(peers[metric].median()),
                       "rank": rank, "of": int(len(col)), "higher_is_better": higher_better}
    return out
