"""Find candidate papers at scale and screen them before any money is spent.

OpenAlex boolean search over title + abstract, paged with a cursor, then a
transparent rule-based screen. The screen exists because broad PFAS searches
are dominated by papers with no field measurements (reviews, treatment and
sorption studies, sensors, human biomonitoring), and every one of those costs
an extraction call and returns nothing.

Every candidate is written to candidates.csv with the decision and the rule
that made it, so the lab can audit or override exclusions.
"""
from __future__ import annotations

import csv
import os
import re
import time
from pathlib import Path

import requests

from .fetch import OPENALEX, norm_doi

DEFAULT_QUERY = (
    '(PFAS OR perfluoroalkyl OR polyfluoroalkyl OR perfluorinated OR PFOS OR PFOA) AND '
    '(river OR lake OR reservoir OR stream OR estuary OR groundwater OR "surface water" OR seawater OR '
    '"coastal water" OR "drinking water" OR "tap water" OR wastewater OR leachate OR sediment OR rainwater OR snow) AND '
    '(occurrence OR distribution OR concentrations OR monitoring OR survey OR sampling OR spatial)'
)

_PFAS = re.compile(r"\bPFAS|PFASs\b|perfluor|polyfluor|\bPFOS\b|\bPFOA\b|\bPFCs?\b|\bPFAAs?\b|GenX|HFPO", re.I)
_MATRIX = re.compile(r"\b(river|lake|reservoir|stream|creek|estuar\w*|delta|gulf|harbou?r|bay|groundwater|"
                     r"ground water|well water|wells?|springs?|aquifer|surface water|seawater|sea water|sea|ocean|"
                     r"coastal|marine|drinking water|tap water|wastewater|sewage|influent|effluent|leachate|landfill|"
                     r"sediment|pore water|wetland|pond|canal|rain\w*|snow|precipitation|watershed|catchment|"
                     r"basin|water)s?\b", re.I)
_WATER_IN_TITLE = re.compile(r"\b(drinking|tap|well|ground|surface|river|lake|sea)\s*water", re.I)
_STRONG_FIELD = re.compile(r"\b(occurrence|distribution|survey|monitoring|spatial|spatiotemporal|levels|"
                           r"concentrations|contamination|profiles?)\b", re.I)
# a removal or modelling paper that also reports field occurrence keeps a chance
_SOFT_EXCLUDES = {"treatment/removal", "modelling only"}
_FIELD = re.compile(r"\b(occurrence|distribution|concentrations?|monitor\w*|survey\w*|sampl\w+|collected|"
                    r"sites?|stations?|spatial|seasonal|levels|contamination|profiles?)\b", re.I)
# Title-level exclusions: these papers essentially never carry per-site field data.
_EXCLUDE_TITLE = [
    ("review", re.compile(r"\b(review|overview|state of the art|meta-analysis|bibliometric|perspective|"
                          r"critical assessment|challenges and|prospects)\b", re.I)),
    ("treatment/removal", re.compile(r"\b(remov\w+|adsor\w+|sorption|degradation|destruction|treatment technolog\w*|"
                                     r"remediation|membrane|electrochemical|photocataly\w+|oxidation|foam fractionation|"
                                     r"filtration|activated carbon|ion exchange|biochar|catalyst)\b", re.I)),
    ("method/sensor", re.compile(r"\b(sensor|detection method|method development|analytical method|"
                                 r"quantification method|passive sampler calibration|non-target screening workflow)\b", re.I)),
    ("human/biota exposure", re.compile(r"\b(serum|blood|plasma|breast milk|human milk|urine|placenta|cord|"
                                        r"cohort|infants?|pregnan\w+|children|mice|rats?|zebrafish|in vitro|cells?|"
                                        r"toxicity|toxicolog\w+|epidemiolog\w+|half-li(fe|ves)|biomonitoring|"
                                        r"elimination|body burden|residents)\b", re.I)),
    ("modelling only", re.compile(r"\b(machine learning|model(l)?ing study|simulation|predict\w+)\b", re.I)),
    ("food/products", re.compile(r"\b(food|foods|dietary|diet|produce|crops?|vegetables?|consumer products?|"
                                 r"packaging|cosmetics?|textiles?|firefighting foam composition)\b", re.I)),
]


def abstract_text(inverted: dict | None) -> str:
    if not inverted:
        return ""
    pos = [(i, w) for w, idx in inverted.items() for i in idx]
    return " ".join(w for _, w in sorted(pos))


_REVIEW_JOURNAL = re.compile(r"\b(reviews?|trends in)\b", re.I)


def screen(title: str, abstract: str, journal: str = "") -> tuple[str, str]:
    """-> ('include' | 'exclude' | 'maybe', reason)."""
    t, a = title or "", abstract or ""
    if journal and _REVIEW_JOURNAL.search(journal):
        return "exclude", f"review journal: {journal}"
    for label, rx in _EXCLUDE_TITLE:
        m = rx.search(t)
        if m:
            if label in _SOFT_EXCLUDES and _STRONG_FIELD.search(t):
                return "maybe", f"{label} paper that also reports occurrence ('{m.group(0)}')"
            if label == "human/biota exposure" and _WATER_IN_TITLE.search(t):
                return "maybe", f"exposure paper that also measures water ('{m.group(0)}')"
            return "exclude", f"{label}: '{m.group(0)}' in title"
    text = f"{t} {a}"
    if not _PFAS.search(text):
        # broad screens ("organic micropollutants") often name PFAS only in the abstract
        return ("exclude", "no PFAS term") if a else ("maybe", "no abstract; no PFAS term in title")
    if not _MATRIX.search(text):
        return "exclude", "no environmental water/sediment matrix"
    n_field = len(set(w.lower() for w in _FIELD.findall(text)))
    if not a:
        # OpenAlex withholds many publisher abstracts; a field-study title is enough to try
        if _PFAS.search(t) and _MATRIX.search(t) and _STRONG_FIELD.search(t):
            return "include", "no abstract; field-study title"
        return ("maybe", "no abstract; title passes") if _MATRIX.search(t) else ("maybe", "no abstract")
    if n_field >= 2:
        return "include", f"field-study terms: {n_field}"
    return "maybe", f"weak field-study signal ({n_field} term)"


class Discoverer:
    def __init__(self, email: str | None = None, delay: float = 0.2, session: requests.Session | None = None):
        self.email = email or os.environ.get("PFAS_CONTACT_EMAIL")
        self.api_key = os.environ.get("OPENALEX_API_KEY")
        self.s = session or requests.Session()
        self.s.headers["User-Agent"] = "GlobalPFAS-scraper/0.1 (academic research)" + (
            f" mailto:{self.email}" if self.email else "")
        self.delay = delay

    def _get(self, params: dict) -> dict:
        if self.email:
            params["mailto"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        for attempt in range(6):
            time.sleep(self.delay)
            r = self.s.get(f"{OPENALEX}/works", params=params, timeout=60)
            if r.status_code in (401, 403):
                raise RuntimeError(f"OpenAlex HTTP {r.status_code}: {r.text[:300]}")
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("OpenAlex kept rate-limiting; set PFAS_CONTACT_EMAIL (polite pool) or OPENALEX_API_KEY")

    def search(self, query: str = DEFAULT_QUERY, years: tuple[int, int] = (2005, 2100), oa_only: bool = False,
               limit: int | None = None) -> list[dict]:
        flt = f"type:article,publication_year:{years[0]}-{years[1]},title_and_abstract.search:{query}"
        if oa_only:
            flt += ",is_oa:true"
        out, cursor, page = [], "*", 1
        sel = "doi,title,publication_year,open_access,ids,abstract_inverted_index,primary_location,authorships"
        while cursor and (limit is None or len(out) < limit):
            params = {"filter": flt, "per-page": 200, "select": sel}
            # OpenAlex: cursor paging needs a (free) key; page= works without one up to 10,000 results
            if self.api_key:
                params["cursor"] = cursor
            elif page * 200 > 10_000:
                print("note: stopped at 10,000 results; set OPENALEX_API_KEY to page further")
                break
            else:
                params["page"] = page
            j = self._get(params)
            page += 1
            for w in j.get("results", []):
                doi = norm_doi(w.get("doi") or "")
                if not doi:
                    continue
                title = w.get("title") or ""
                abstract = abstract_text(w.get("abstract_inverted_index"))
                journal = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "") or ""
                decision, reason = screen(title, abstract, journal)
                out.append({
                    "doi": doi, "title": title, "year": w.get("publication_year"),
                    "oa_status": (w.get("open_access") or {}).get("oa_status", ""),
                    "has_pmcid": bool((w.get("ids") or {}).get("pmcid")),
                    "journal": journal,
                    "decision": decision, "reason": reason,
                    "continent": "", "country": "", "reference": title,
                    "abstract": abstract,   # not written to candidates.csv; used by tools/rank_candidates.py
                })
            cursor = j.get("meta", {}).get("next_cursor") if self.api_key else "page"
            if not j.get("results"):
                break
        return out[:limit] if limit else out


def write_candidates(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["doi", "decision", "reason", "year", "oa_status", "has_pmcid", "journal", "title"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
