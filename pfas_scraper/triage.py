"""Pick which chunks are worth sending to the LLM.

A chunk scores points for: compound names (PFOS, PFOA...), coordinates,
dense numbers, and sampling words (site, station, latitude). We always keep
the first pages of the main paper (abstract + methods carry sampling dates,
water type and analysis method), then the top-scoring data chunks up to a
character budget. Every decision is logged so you can see why a page was
dropped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .ingest import Chunk, Paper
from .schema import LabSchema

COORD_RE = re.compile(
    r"\b\d{1,3}\.\d{3,}\b"                       # 30.7527 (decimal degrees)
    r"|\d{1,3}\s?[°º]\s?\d{1,2}(?:\.\d+)?\s?['′´’]"  # 30°45' / 30° 45´ / 121°18.981′
    r"|\b[NSEW]\s?\d{1,3}[.°]\d+"                # N 30.75
    r"|\b\d{1,3}[.°]\d+\s?°?\s?[NSEW]\b"         # 30.75 N
)
NUM_RE = re.compile(r"(?<![\w.])(?:<\s?)?\d+(?:\.\d+)?(?![\w.])")
SITE_WORDS = re.compile(r"\b(site|station|sampling point|latitude|longitude|GPS|coordinates|"
                        r"sample ID|sampling location)\b", re.I)
ND_WORDS = re.compile(r"\b(ND|n\.d\.|<LOD|<LOQ|<MQL|<MDL|BDL)\b")


# previews of spreadsheet chunks (header + first and last rows); ~100k tokens at most
SHEET_BUDGET_CHARS = 400_000


@dataclass
class TriageResult:
    keep: list[Chunk]
    log: list[dict]
    flags: list[str]


def _score(chunk: Chunk, compound_re: re.Pattern) -> dict:
    t = chunk.text
    n_comp = len(compound_re.findall(t))
    n_coord = len(COORD_RE.findall(t))
    n_num = len(NUM_RE.findall(t))
    n_site = len(SITE_WORDS.findall(t))
    n_nd = len(ND_WORDS.findall(t))
    density = n_num / max(len(t), 1) * 1000
    score = n_comp * 2 + n_coord * 3 + n_site * 4 + n_nd + density
    is_ref = bool(re.search(r"^\s*(References|Bibliography)\s*$", t, re.M)) and n_coord < 3
    return dict(tag=chunk.tag, chars=len(t), compounds=n_comp, coords=n_coord,
                site_words=n_site, nd=n_nd, density=round(density, 1),
                score=round(score * (0.3 if is_ref else 1.0), 1))


def triage(paper: Paper, schema: LabSchema, budget_chars: int = 120_000,
           keep_first_pages: int = 3) -> TriageResult:
    names = sorted({c for c in schema.compounds} | {"PFUA", "PFDoDA", "PFAS"}, key=len, reverse=True)
    compound_re = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b")

    from .extract import _preview   # a spreadsheet costs only its preview: table_maps read the full sheet in code

    def cost(c: Chunk) -> int:
        return len(_preview(c.text))

    log, keep, used = [], [], 0
    sheet_used = 0   # spreadsheets have their own budget (SHEET_BUDGET_CHARS)
    scored = [(c, _score(c, compound_re)) for c in paper.chunks]

    # 1) methods/abstract: first pages of the main paper, always kept
    for c, s in scored:
        if c.source == "main" and c.page <= keep_first_pages:
            keep.append(c); used += cost(c)
            s["decision"] = "keep: methods/abstract"
    # 2) data chunks by score until the budget runs out
    rest = sorted([(c, s) for c, s in scored if "decision" not in s],
                  key=lambda x: -x[1]["score"])
    for c, s in rest:
        if s["score"] < 15:
            s["decision"] = "drop: low score"
        elif c.text.startswith("[sheet: "):
            if sheet_used + cost(c) > SHEET_BUDGET_CHARS:
                s["decision"] = "drop: over sheet budget"
            else:
                keep.append(c); sheet_used += cost(c)
                s["decision"] = "keep: sheet"
        elif used + cost(c) > budget_chars:
            s["decision"] = "drop: over budget"
        else:
            keep.append(c); used += cost(c)
            s["decision"] = "keep: data"
    log = [s for _, s in scored]

    flags = []
    if not paper.si:
        si_mentions = sum(len(re.findall(r"supplementary|supporting information|\bTable S\d", c.text, re.I))
                          for c in paper.chunks)
        if si_mentions >= 3:
            flags.append(f"NO_SI_PROVIDED: paper cites Supplementary data {si_mentions}x "
                         f"but no SI file was given; per-site values may be SI-only")
    if not any(s["coords"] >= 3 for s in log):
        flags.append("NO_COORDINATES_FOUND: no chunk contains 3+ coordinate-like values")

    keep.sort(key=lambda c: (c.source != "main", c.source, c.page))
    return TriageResult(keep, log, flags)
