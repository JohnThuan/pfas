"""Grounding: does every extracted number actually occur in the paper text?

The model is told to copy values verbatim and cite the chunk they came from.
This checks both promises against the text the scraper ingested:

  cited      the number occurs in a chunk matching the cited source/page
  elsewhere  the number occurs in the paper, but not where the model said
  not_found  the number does not occur anywhere: invented, read off a figure
             image, or mis-transcribed. These rows must not reach the model.
  n/a        censored text (ND, <LOQ) or a format we cannot check

Coordinates printed in decimal degrees get the same check, because a model
that "helpfully" geocodes a city name produces plausible but unpublished
coordinates.
"""
from __future__ import annotations

import csv
import io
import re

from functools import lru_cache

from .ingest import Chunk

_SRC_KIND = re.compile(r"\b(main|SI)\b", re.I)
_SRC_PAGES = re.compile(r"\bp(\d+)(?:\s*[-–]\s*p?(\d+))?", re.I)
_NUM = re.compile(r"\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")


def _norm_text(t: str) -> str:
    if t.startswith("[sheet: "):
        # CSV delimiters would look like thousands separators ('…,63,…'); cells keep their own commas
        head, _, body = t.partition("\n")
        t = head + "\n" + "\n".join("\t".join(r) for r in csv.reader(io.StringIO(body)))
    return t.replace("\u2212", "-").replace("\u2013", "-").replace("\u00a0", " ")


def _core_number(raw) -> str | None:
    s = str(raw or "").strip().replace("\u2212", "-").replace(" ", "")
    s = s.lstrip("<≤>≥~").lstrip("-")
    m = _NUM.fullmatch(s)
    return m.group(0) if m else None


@lru_cache(maxsize=65536)
def _forms(num: str) -> tuple[str, ...]:
    """Spellings of a printed number to look for: '0.38' also as '0,38' and '.38'."""
    forms = [num]
    if "." in num:
        forms.append(num.replace(".", ","))
        if num.startswith("0."):
            forms.append(num[1:])
    elif "," in num:
        forms.append(num.replace(",", "."))
    return tuple(dict.fromkeys(forms))


@lru_cache(maxsize=65536)
def _pattern(f: str) -> re.Pattern:
    """'0.38' should match '0.38', '0.380', '0,38' and '.38', but not '10.38' or '0.385'."""
    tail = r"0*(?![\d])" if re.search(r"[.,]", f) else r"(?![\d.,]\d)"
    # '36.82' may follow a list comma ('-1.27,36.82'); a bare '234' must not
    # match inside '1,234'
    head = r"(?<![\d.])" if "." in f else r"(?<![\d.,])"
    return re.compile(head + re.escape(f) + tail)


def _cited_chunks(source: str | None, chunks: list[Chunk]) -> list[Chunk]:
    if not source:
        return []
    kind = _SRC_KIND.search(source)
    pages: set[int] = set()
    for m in _SRC_PAGES.finditer(source):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        if b < a or b - a > 20:
            b = a
        pages.update(range(a, b + 1))
    out = []
    for c in chunks:
        is_si = c.source.startswith("SI")
        if kind and (kind.group(1).lower() == "si") != is_si:
            continue
        if pages and c.page not in pages:
            continue
        if kind or pages:
            out.append(c)
    return out


class Grounder:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = [Chunk(c.source, c.page, _norm_text(c.text)) for c in chunks]
        self._hits: dict[tuple[str, int], bool] = {}   # (number, chunk) -> found; the same numbers recur a lot

    def _find(self, num: str, chunks: list[Chunk]) -> bool:
        return any(self._in_chunk(num, c) for c in chunks)

    def _in_chunk(self, num: str, c: Chunk) -> bool:
        k = (num, id(c))
        if k not in self._hits:
            # plain substring test first: most chunks fail it, and it is far cheaper than a regex
            self._hits[k] = any(f in c.text and _pattern(f).search(c.text) is not None for f in _forms(num))
        return self._hits[k]

    def value(self, raw, source: str | None) -> str:
        num = _core_number(raw)
        if num is None:
            return "n/a"
        if self._find(num, _cited_chunks(source, self.chunks)):
            return "cited"
        if self._find(num, self.chunks):
            return "elsewhere"
        return "not_found"

    def coordinate(self, raw, source: str | None) -> str:
        s = str(raw or "").strip()
        if not s:
            return "n/a"
        if re.search(r"[°º'′\"″]", s) or re.search(r"\d\s+\d", s):
            # DMS: every number group must appear, in any chunk
            groups = _NUM.findall(s)
            if not groups:
                return "n/a"
            return "elsewhere" if all(self._find(g, self.chunks) for g in groups) else "not_found"
        return self.value(s.lstrip("NSEWnsew ").rstrip("NSEWnsew "), source)


def ground(extraction: dict, chunks: list[Chunk]) -> dict:
    """-> {'values': {(sample, compound, raw): status}, 'coords': {sample: status},
           'issues': [...], 'summary': {...}}"""
    g = Grounder(chunks)
    issues: list[dict] = []
    values: dict[tuple, str] = {}
    counts = {"cited": 0, "elsewhere": 0, "not_found": 0, "n/a": 0}
    for m in extraction.get("measurements", []):
        st = g.value(m.get("value"), m.get("source"))
        values[(m.get("sample_name"), m.get("compound"), str(m.get("value")))] = st
        counts[st] += 1
        if st == "not_found":
            issues.append({"level": "error", "sample": m.get("sample_name"), "source": m.get("source"),
                           "issue": f"QC_UNGROUNDED: {m.get('compound')}={m.get('value')} does not occur "
                                    "anywhere in the ingested text (figure reading or invented)"})
    coords: dict[str, str] = {}
    for s in extraction.get("sites", []):
        parts = [g.coordinate(s.get(k), s.get("source")) for k in ("latitude", "longitude")]
        st = ("not_found" if "not_found" in parts else
              "n/a" if all(p == "n/a" for p in parts) else
              "cited" if all(p in ("cited", "n/a") for p in parts) else "elsewhere")
        coords[s.get("sample_name")] = st
        if st == "not_found":
            issues.append({"level": "error", "sample": s.get("sample_name"), "source": s.get("source"),
                           "issue": f"QC_COORD_UNGROUNDED: coordinates {s.get('latitude')}, {s.get('longitude')} "
                                    "do not occur in the ingested text (geocoded or invented)"})
    checked = counts["cited"] + counts["elsewhere"] + counts["not_found"]
    summary = {
        "values_checked": checked,
        "values_grounded": counts["cited"] + counts["elsewhere"],
        "values_in_cited_chunk": counts["cited"],
        "values_not_found": counts["not_found"],
        "grounding_rate": round((counts["cited"] + counts["elsewhere"]) / checked, 4) if checked else None,
        "coords_not_found": sum(1 for v in coords.values() if v == "not_found"),
    }
    return {"values": values, "coords": coords, "issues": issues, "summary": summary}
