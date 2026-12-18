"""Expand the model's compact output into plain sites + measurements.

Two compact forms exist because output tokens, not input tokens, limit how
much one call can extract:

  non_detects  one entry per sample listing every compound printed as ND
  table_maps   a description of a spreadsheet table (which columns hold the
               sample name, date, coordinates and compounds); the code then
               reads every cell itself, so a 20,000-cell SI sheet costs the
               model a few hundred tokens and cannot be mis-transcribed

Cells are read from the same CSV text the model saw, so every value keeps
its chunk tag and passes the grounding check by construction.
"""
from __future__ import annotations

import copy
import csv
import io
import re

from .ingest import Chunk
from .normalize import _skey, norm_unit
from .schema import isomer_total_name

_UNIT_IN_HEADER = re.compile(r"^(?P<name>.*?)\s*[\(\[](?P<unit>[^\)\]]*/[^\)\]]*)[\)\]]\s*$")
_SUM_HEADER = re.compile(r"^\s*(Σ|∑|sum\b|total\b)", re.I)
_CENSORED = re.compile(r"^(nd|nf|n\.\s?d\.?|n\.?q\.?|b\.?d\.?l?|bql|not detected|<.*)$", re.I)
_NUMERIC = re.compile(r"^-?\d+(?:[.,]\d+)?(?:[eE]-?\d+)?$")
_SUMMARY_ROW = re.compile(r"^(min(imum)?|max(imum)?|mean|average|avg|median|geomean|sum|total|std|s\.?d\.?|stdev|"
                          r"n|count|range|df|p\d{2})\s*[:.]?\s*$|^(%|detection|frequency|percentile|geometric mean)",
                          re.I)


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s or "").replace("\u00a0", " ")).strip().casefold()


def _is_value(cell: str) -> bool:
    c = cell.strip()
    return bool(_NUMERIC.match(c) or _CENSORED.match(c))


def _clean_date(raw: str) -> str:
    s = str(raw or "").strip()
    if re.fullmatch(r"\d{12}", s):                     # yyyymmddhhmm (USGS style)
        return f"{s[:4]}-{s[4:6]}-{s[6:8]} {s[8:10]}:{s[10:12]}"
    if re.fullmatch(r"(19|20)\d{6}", s):                # yyyymmdd
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    s = re.sub(r"[ T]00:00(:00)?$", "", s)
    return re.sub(r"(\d{1,2}:\d{2}):\d{2}$", r"\1", s)


def _split_header(h: str) -> tuple[str, str | None]:
    m = _UNIT_IN_HEADER.match(h)
    return (m.group("name").strip(), m.group("unit").strip()) if m else (h.strip(), None)


_PFAS_LIKE = re.compile(r"PF[A-Z]|FTS|FOSA|FOSE|HFPO|ADONA|PAP\b|F-?53B|PFESA|FTC?A\b")
_NOT_CONC = re.compile(r"\b(load|flux|flow|discharge|ratio|percent|fraction|recovery)\b|%", re.I)


def _looks_like_compound(h: str) -> bool:
    """A PFAS column the template does not know ('HFPO-TA (ng/L)'); not class sums ('PFCA', 'SumPFSA') or notes."""
    name, unit = _split_header(h)
    return bool(_PFAS_LIKE.search(name)) and len(name) <= 40 and not _NOT_CONC.search(h) and not re.match(
        r"\s*(Σ|∑|sum|total)|(PFAS|PFCA|PFSA|PFEA|PFECA|PFESA|FTS|FTCA|FASA|PAP)s?\s*$|.*\b(type|propor|concentration)", name, re.I)


def _header_compound(h: str, schema) -> tuple[str, str | None, str] | None:
    """'PFMOPrA or PMPA (ng/L)' / 'PFODA - added 12-16-19* (ng/L)' -> (printed name, unit, canonical).
    Loads, fluxes, percentages and sums are not concentrations and return None."""
    name, unit = _split_header(h)
    if not name or _NOT_CONC.search(h) or (_SUM_HEADER.match(name) and not isomer_total_name(name)):
        return None
    if unit and norm_unit(unit)[0] is None:
        return None
    base = re.sub(r"\s+-\s+added\b.*$", "", name).rstrip("* ").strip()
    for alt in [base] + re.split(r"\s+or\s+|\s*/\s*", base):
        canon = schema.canonical_compound(alt.strip())
        if canon is not None:
            return alt.strip(), unit, canon
    if schema.is_isomer(base):   # "L-PFOS": kept under its own name, to_rows() adds the isomers up
        return base, unit, base.casefold()
    return None


def _find_chunk(tag: str, chunks: list[Chunk]) -> Chunk | None:
    t = _norm(tag).strip("[]")
    for c in chunks:
        if _norm(c.tag) == t:
            return c
    for c in chunks:   # model dropped the "SI:" prefix or the file extension
        if t and (t in _norm(c.tag) or _norm(c.tag) in t):
            return c
    return None


def _sheet_rows(chunk: Chunk) -> list[list[str]]:
    body = chunk.text.split("\n", 1)[1] if chunk.text.startswith("[sheet: ") else chunk.text
    return [[c.strip() for c in r] for r in csv.reader(io.StringIO(body))]


class _MapError(Exception):
    pass


def _expand_map(tm: dict, chunks: list[Chunk], schema, template_sites: dict) -> tuple[list, list, list]:
    chunk = _find_chunk(tm.get("chunk", ""), chunks)
    if chunk is None:
        raise _MapError(f"chunk '{tm.get('chunk')}' not found")
    rows = _sheet_rows(chunk)
    want = [_norm(h) for h in tm.get("header_cells", []) if str(h).strip()]
    if not want:
        raise _MapError("no header_cells given")
    hi = next((i for i, r in enumerate(rows) if all(w in {_norm(c) for c in r} for w in want)), None)
    if hi is None:
        raise _MapError(f"header row with {tm.get('header_cells')} not found in {chunk.tag}")
    header = rows[hi]

    def col(name: str | None, required: bool = False) -> int | None:
        if not name:
            return None
        n = _norm(name)
        for r in rows[hi:hi + 6]:   # sub-header rows ("Date" under "Compound Name")
            for j, c in enumerate(r):
                if _norm(c) == n:
                    return j
        if required:
            raise _MapError(f"column '{name}' not found in {chunk.tag}")
        return None

    c_name = col(tm.get("sample_name_column"), required=bool(tm.get("sample_name_column")))
    fixed_name = (tm.get("sample_name") or "").strip()
    if c_name is None and not fixed_name:
        raise _MapError("need sample_name_column or sample_name")
    c_type, c_date = col(tm.get("sample_type_column")), col(tm.get("date_column"))
    c_lat, c_lon, c_depth = col(tm.get("latitude_column")), col(tm.get("longitude_column")), col(tm.get("depth_column"))
    c_unit = col(tm.get("unit_column"))
    meta_cols = {c for c in (c_name, c_type, c_date, c_lat, c_lon, c_depth, c_unit) if c is not None}

    layout = tm.get("layout", "wide")
    comp_cols: list[tuple[int, str, str | None]] = []   # (column, compound as printed, unit from header)
    c_comp = c_val = None
    if layout == "long":
        c_comp, c_val = col(tm.get("compound_column"), True), col(tm.get("value_column"), True)
    else:
        names = tm.get("compound_columns") or []
        cols = [j for j in (col(n) for n in names) if j is not None] if names else range(len(header))
        seen_canon: set[str] = set()
        skipped_cols: list[str] = []
        for j in cols:
            if j in meta_cols:
                continue
            hc = _header_compound(header[j], schema)
            if hc is None:
                if names:   # the model named it, so keep it and let normalization report it
                    comp_cols.append((j, *_split_header(header[j])))
                elif _looks_like_compound(header[j]):
                    skipped_cols.append(header[j])
                continue
            printed, unit, canon = hc
            if canon in seen_canon:   # same compound under a second name: keep the first column
                continue
            seen_canon.add(canon)
            comp_cols.append((j, printed, unit))
        if not comp_cols:
            raise _MapError(f"no compound columns recognised in {chunk.tag}")
    # co-measured water quality (pH, TOC, DOC, TSS, temperature ...): unit only from its own header
    wq_cols = [(j, *_split_header(header[j])) for j in (col(n) for n in tm.get("water_quality_columns") or [])
               if j is not None and j not in meta_cols]

    zero_nd = tm.get("zero_means") == "non-detect"
    src = tm.get("source") or ""

    def cell(r: list[str], j: int | None) -> str:
        return r[j] if j is not None and j < len(r) else ""

    samples: list[dict] = []
    skipped_summary = 0
    for i in range(hi + 1, len(rows)):
        r = rows[i]
        if any(_SUMMARY_ROW.match(cell(r, j)) for j in (c_name, c_date, 0) if j is not None):
            skipped_summary += 1   # min/max/mean/% detection rows under the data
            continue
        if c_date is not None and cell(r, c_date) and not re.search(r"\d", cell(r, c_date)):
            continue
        if layout == "long":
            vals = [(cell(r, c_comp), cell(r, c_val), cell(r, c_unit) or tm.get("unit"))]
        else:
            vals = [(name, cell(r, j), tm.get("unit") or hunit or cell(r, c_unit)) for j, name, hunit in comp_cols]
        if layout != "long":
            vals += [(name, cell(r, j), hunit or "") for j, name, hunit in wq_cols]
        if not any(_is_value(v) for _, v, _ in vals):
            continue   # sub-header, notes or blank row
        name = cell(r, c_name) if c_name is not None else fixed_name
        if not name:
            continue
        samples.append({"row": i + 1, "name": name, "date": _clean_date(cell(r, c_date)), "row_cells": r,
                        "vals": [(cmp, v, u) for cmp, v, u in vals if v not in ("", None)]})
    if not samples:
        raise _MapError(f"no data rows under the header in {chunk.tag}")

    counts: dict[str, int] = {}
    for s in samples:
        counts[s["name"]] = counts.get(s["name"], 0) + 1
    used: set[str] = set()
    for s in samples:   # lab convention: repeated sampling of a site gets a suffix, e.g. "S3_2018-06-10"
        uid = s["name"]
        if counts[s["name"]] > 1 or layout == "long":
            uid = f"{s['name']}_{s['date']}" if s["date"] else s["name"]
        if layout != "long" and uid in used:
            uid = f"{uid}_r{s['row']}"
        used.add(uid)
        s["uid"] = uid

    sites, meas, notes = {}, [], []
    if layout != "long" and skipped_cols:
        notes.append(f"COLUMNS_SKIPPED: {', '.join(skipped_cols)} in {chunk.tag} look like PFAS but are not in the "
                     "template; values NOT extracted")
    for s in samples:
        r = s["row_cells"]
        tpl = template_sites.get(_skey(s["name"]), {})
        stype = cell(r, c_type) or tm.get("sample_type") or tpl.get("sample_type")
        source = f"{chunk.tag} row {s['row']} ({src})" if src else f"{chunk.tag} row {s['row']}"
        if s["uid"] not in sites:
            sites[s["uid"]] = {
                "sample_name": s["uid"], "sample_type": stype,
                "latitude": cell(r, c_lat) or tpl.get("latitude"), "longitude": cell(r, c_lon) or tpl.get("longitude"),
                "sample_date": s["date"] or tpl.get("sample_date"),
                "sampling_depth_m": cell(r, c_depth) or tpl.get("sampling_depth_m"),
                "water_body": tpl.get("water_body"),
                "source": source if (c_lat is not None or not tpl) else tpl.get("source"),
                "_base": _skey(s["name"]),
            }
        for cmp, v, u in s["vals"]:
            if zero_nd and _NUMERIC.match(v) and float(v.replace(",", ".")) == 0:
                v = "ND"
            meas.append({"sample_name": s["uid"], "sample_type": stype, "compound": cmp, "value": v,
                         "unit": u or "", "source": source})
    notes.append(f"TABLE_MAP: read {len(meas)} values for {len(sites)} samples from {chunk.tag}"
                 + (f"; skipped {skipped_summary} summary rows" if skipped_summary else ""))
    return list(sites.values()), meas, notes


def expand(extraction: dict, chunks: list[Chunk], schema) -> tuple[dict, list[dict]]:
    """-> (extraction with value_tables + non_detects + table_maps turned into sites/measurements, issues)."""
    ext = copy.deepcopy(extraction)
    issues: list[dict] = []
    meas = ext.setdefault("measurements", [])
    sites = ext.setdefault("sites", [])

    # value_tables: compact copies of printed tables (compounds once, a row of values per sample)
    for vt in ext.get("value_tables", []) or []:
        comps = vt.get("compounds") or []
        for row in vt.get("rows", []) or []:
            vals = row.get("values") or []
            if len(vals) != len(comps):
                issues.append({"level": "error", "sample": row.get("sample_name"), "source": vt.get("source"),
                               "issue": f"VALUE_TABLE_ROW: {len(vals)} values for {len(comps)} compounds; row NOT extracted"})
                continue
            for comp, v in zip(comps, vals):
                if v is None or str(v).strip() in ("", "-", "—", "–", "NA", "n.a.", "N/A"):
                    continue   # not analysed
                meas.append({"sample_name": row.get("sample_name"),
                             "sample_type": row.get("sample_type") or vt.get("sample_type"),
                             "compound": comp, "value": str(v), "unit": vt.get("unit"), "source": vt.get("source")})

    have = {(_skey(m.get("sample_name")), str(m.get("compound")).strip().upper()) for m in meas}
    for nd in ext.get("non_detects", []) or []:
        for comp in nd.get("compounds", []) or []:
            k = (_skey(nd.get("sample_name")), str(comp).strip().upper())
            if k in have:
                continue
            have.add(k)
            meas.append({"sample_name": nd.get("sample_name"), "sample_type": nd.get("sample_type"),
                         "compound": comp, "value": nd.get("value") or "ND", "unit": nd.get("unit"),
                         "source": nd.get("source")})

    template_sites = {_skey(s.get("sample_name")): s for s in sites}
    expanded_bases: set[str] = set()
    for tm in ext.get("table_maps", []) or []:
        try:
            new_sites, new_meas, notes = _expand_map(tm, chunks, schema, template_sites)
        except _MapError as e:
            issues.append({"level": "error", "sample": "*", "source": tm.get("source"),
                           "issue": f"TABLE_MAP_FAILED: {e}; values in this table were NOT extracted"})
            continue
        for s in new_sites:
            if _skey(s["sample_name"]) != s["_base"]:
                expanded_bases.add(s["_base"])
            s.pop("_base", None)
        sites.extend(new_sites)
        meas.extend(new_meas)
        issues += [{"level": "review" if n.startswith("COLUMNS_SKIPPED") else "info", "sample": "*", "source": tm.get("source"), "issue": n} for n in notes]
    if expanded_bases:   # the per-site template was split into one site per sampling date
        ext["sites"] = [s for s in sites if _skey(s.get("sample_name")) not in expanded_bases]
    return ext, issues
