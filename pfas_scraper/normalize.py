"""Deterministic cleanup of the LLM's verbatim output into the lab template.

Everything here is plain Python on purpose: the LLM only *reads*, code does
all conversions, so a reviewer can check the rules in one file.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime

from .schema import METHOD_UNKNOWN, METHOD_UNNAMED, SAMPLE_TYPES, LabSchema

# ---------- values ----------
# Lab convention (from the hand-extracted sheets): keep censored values as
# text ("ND", "<LOQ", "<0.05"); numbers as numbers.
_ND = re.compile(r"^(nd|n\.d\.?|not detected|bdl|<\s*(lod|loq|mdl|mql|mrl|dl|ql))$", re.I)
_LT = re.compile(r"^<\s*(\d+(?:\.\d+)?)$")
_NUM = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE]-?\d+)?$")

# conversion factor to ng/L (water) or ng/g (solids)
_UNIT = {
    "ng/l": ("ng/L", 1.0), "ngl-1": ("ng/L", 1.0), "ng l-1": ("ng/L", 1.0),
    "pg/l": ("ng/L", 1e-3), "pgl-1": ("ng/L", 1e-3), "pg l-1": ("ng/L", 1e-3),
    "ug/l": ("ng/L", 1e3), "µg/l": ("ng/L", 1e3), "μg/l": ("ng/L", 1e3),
    "ng/ml": ("ng/L", 1e3), "ppt": ("ng/L", 1.0),
    "ng/g": ("ng/g", 1.0), "ng/g dw": ("ng/g", 1.0), "ng/g ww": ("ng/g", 1.0),
    "ng g-1": ("ng/g", 1.0), "ng g-1 dw": ("ng/g", 1.0), "pg/g": ("ng/g", 1e-3),
    "ng/kg": ("ng/g", 1e-3), "ug/kg": ("ng/g", 1.0), "µg/kg": ("ng/g", 1.0),
}


def norm_unit(u: str | None) -> tuple[str | None, float | None]:
    if not u:
        return None, None
    k = u.strip().lower().replace("⁻¹", "-1").replace("−", "-")
    k = re.sub(r"\s+", " ", k)
    if k in _UNIT:
        return _UNIT[k]
    k2 = k.replace(" ", "")
    for key, val in _UNIT.items():
        if key.replace(" ", "") == k2:
            return val
    return None, None


def _decimal_comma(v: str) -> tuple[str, str | None]:
    """'0,078' (European decimal) -> '0.078'; '1,234' (thousands) -> '1234'.
    '12,345.6' keeps the comma as a thousands separator. A lone ',ddd' after a
    non-zero integer is genuinely ambiguous and is refused."""
    core = v.lstrip("<≤ ")
    if "," not in core or "." in core:
        return v.replace(",", ""), None
    if re.fullmatch(r"\d{1,3}(,\d{3})+", core) and not core.startswith("0,"):
        if re.fullmatch(r"\d{1,3},\d{3}", core):
            return v, f"ambiguous comma in '{v}' (decimal or thousands?)"
        return v.replace(",", ""), None
    if re.fullmatch(r"\d+,\d+", core):
        return v.replace(",", "."), None
    return v.replace(",", ""), None


def norm_value(raw: str, factor: float) -> tuple[object, str | None]:
    """Return (value for the CSV, problem or None)."""
    v = str(raw).strip().replace("−", "-")
    v, comma_err = _decimal_comma(v)
    if comma_err:
        return None, comma_err
    if v in ("", "-", "—", "–", "/", "NA", "n.a.", "N/A"):
        return None, None
    if _ND.match(v):
        return ("ND" if v.lower().startswith(("nd", "n.d", "not", "bdl")) else v.replace(" ", "")), None
    m = _LT.match(v)
    if m:
        return f"<{_fmt(float(m.group(1)) * factor)}", None
    if _NUM.match(v):
        return _fmt_num(float(v) * factor), None
    return None, f"unparseable value '{raw}'"


def _fmt(x: float) -> str:
    return f"{x:.10g}"


# Non-detects as "<limit" (lab protocol, section 3): the model trained on this data needs the number to use
# the sample. "ND"/"<LOD"/"<MDL" take the compound's LOD (MDL); "<LOQ"/"<MQL"/"<RL" take its LOQ.
_LOQ_MARK = re.compile(r"(loq|mql|mrl|ql|rl)$", re.I)


def nd_to_limit(marker: str, lod_rec: dict | None, unit: str | None) -> tuple[str, str | None]:
    """'ND' -> '<0.3' using the paper's limit table (same unit only). Returns (value, note).
    The marker is kept, with a note, when the paper prints no usable limit for that compound."""
    if lod_rec is None:
        return marker, "no limit printed for this compound"
    if lod_rec.get("Units") != unit:
        return marker, f"limit is in {lod_rec.get('Units')} but the sample is in {unit}"
    lod, loq = lod_rec.get("LOD_Limit of Detection"), lod_rec.get("LOQ_Limit of Quantification")
    want_loq = bool(_LOQ_MARK.search(marker))
    for i, lim in enumerate((loq, lod) if want_loq else (lod, loq)):
        try:
            lim = float(lim)
        except (TypeError, ValueError):
            continue
        note = None if i == 0 else f"written with the {'LOD' if want_loq else 'LOQ'} (no {'LOQ' if want_loq else 'LOD'} printed)"
        return f"<{_fmt(lim)}", note
    return marker, "limit table has no value for this compound"


def _fmt_num(x: float):
    r = float(f"{x:.10g}")
    return int(r) if r.is_integer() and abs(r) < 1e15 else r


# ---------- coordinates ----------
_DMS = re.compile(
    r"(?P<hem1>[NSEW])?\s*(?P<d>-?\d{1,3}(?:\.\d+)?)\s*[°º]?\s*"
    r"(?:(?P<m>\d{1,2}(?:\.\d+)?)\s*['′’´]\s*)?"
    r"(?:(?P<s>\d{1,2}(?:\.\d+)?)\s*(?:\"|″|''|’’|¨|”)\s*)?(?P<hem2>[NSEW])?", re.I)


def parse_coord(raw: str | None, axis: str) -> tuple[float | None, str | None]:
    if raw is None or str(raw).strip() == "":
        return None, None
    s = str(raw).strip().replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    m = _DMS.fullmatch(s)
    if not m:
        return None, f"unparseable {axis} '{raw}'"
    d = float(m.group("d"))
    mins = float(m.group("m") or 0)
    secs = float(m.group("s") or 0)
    val = abs(d) + mins / 60 + secs / 3600
    hem = (m.group("hem1") or m.group("hem2") or "").upper()
    if d < 0 or hem in ("S", "W"):
        val = -val
    lim = 90 if axis == "lat" else 180
    if abs(val) > lim:
        return None, f"{axis} out of range '{raw}'"
    return round(val, 6), None


# ---------- dates ----------
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def parse_date(raw: str | None) -> dict:
    """-> {'year','month','date'} with date as M/D/YYYY when a full date exists."""
    out = {"year": None, "month": None, "date": None, "time": None}
    if not raw:
        return out
    s = str(raw).strip()
    tm = re.search(r"\b(\d{1,2}:\d{2})\b", s)
    out["time"] = tm.group(1) if tm else None
    m = re.fullmatch(r"((?:19|20)\d{2})[./-](\d{1,2})[./-](\d{1,2})(?:\s+\d{1,2}:\d{2})?", s)
    if m:
        y, mo, d = map(int, m.groups())
        return {"year": y, "month": mo, "date": f"{mo}/{d}/{y}", "time": out["time"]}
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d %B %Y", "%B %d, %Y", "%d %b %Y", "%b %d, %Y", "%Y/%m/%d"):
        try:
            dt = datetime.strptime(s, fmt)
            return {"year": dt.year, "month": dt.month, "date": f"{dt.month}/{dt.day}/{dt.year}", "time": out["time"]}
        except ValueError:
            pass
    y = re.findall(r"\b(19|20)\d{2}\b", s)
    years = re.findall(r"\b(?:19|20)\d{2}\b", s)
    if years:
        out["year"] = int(years[0]) if len(set(years)) == 1 else None
    mon = [v for k, v in _MONTHS.items() if re.search(rf"\b{k}", s, re.I)]
    if len(mon) == 1:
        out["month"] = mon[0]
    return out


def norm_sample_type(raw: str | None) -> str | None:
    if not raw:
        return None
    for t in SAMPLE_TYPES:
        if raw.strip().lower() == t.lower():
            return t
    # Whole-word rules, checked in this order (lab protocol, section 5). Substrings caused mix-ups before:
    # "sea" in "season", "ground" in "background", "rain" in "drainage", "tap" in "Tapajos".
    for t, rx in _SAMPLE_TYPE_RULES:
        if rx.search(raw):
            return t
    return "Other"


def _rx(words: str) -> re.Pattern:
    return re.compile(rf"\b(?:{words})\b", re.I)


_SURFACE_WORDS = (r"rivers?|riverine|lakes?|streams?|creeks?|brooks?|canals?|ditch(?:es)?|channels?|ponds?|reservoirs?|"
                  r"tributar(?:y|ies)|wetlands?|marsh(?:es)?|swamps?|impoundments?|surface\s*waters?|fresh\s*waters?")
_SAMPLE_TYPE_RULES = [
    # not template rows (protocol: own sheet), so they must not be mistaken for water or sediment
    ("Other", _rx(r"pore\s*waters?|interstitial\s*waters?|suspended\s*(?:particulate|solids|sediments?)|spm|"
                  r"sludge|biosolids?|dust|air|foam")),
    ("Sediment or Soil", _rx(r"sediments?|soils?|dirt|mud|silt|clay|sand|bed\s*material")),
    ("Fish Tissue", re.compile(r"^(?!.*\bwaters?\b).*\b(?:fish|biota|tissues?|shellfish|mussels?|oysters?|clams?|crabs?|"
                               r"shrimps?|bivalves?|molluscs?|mollusks?|invertebrates?|plankton|birds?|eggs?|livers?|"
                               r"muscles?|plasma|serum)\b", re.I)),          # "fish pond water" stays water
    ("Landfill Leachate", _rx(r"leachates?")),
    # wastewater/landfill words only when no river or lake word: "river water below a WWTP effluent" is surface water
    ("Waste Water (Unsepecified)", re.compile(rf"^(?!.*\b(?:{_SURFACE_WORDS})\b).*\b(?:effluents?|influents?|sewage|"
                                              r"waste\s*waters?|wastewaters?)\b", re.I)),
    ("Landfill Leachate", re.compile(rf"^(?!.*\b(?:{_SURFACE_WORDS})\b).*\blandfills?\b", re.I)),
    ("Ocean_Marine_or_Sea", _rx(r"seas?|sea\s*waters?|seawaters?|marine|oceans?|oceanic|coastal|coasts?|estuar(?:y|ies|ine)|"
                                r"bays?|harbou?rs?|lagoons?|gulfs?|fjords?|tidal|brackish|saline\s*waters?")),
    ("Snow", _rx(r"snow|snowmelt|ice\s*cores?")),
    ("Rain Water", _rx(r"rain|rainwater|rain\s*water|precipitation|wet\s*deposition|stormwater\s*runoff")),
    ("Ground Water", _rx(r"ground\s*waters?|groundwaters?|wells?|boreholes?|aquifers?|spring\s*waters?|karst\s*springs?")),
    ("Tap Water", _rx(r"tap|tap\s*waters?|drinking\s*waters?|potable|finished\s*waters?|distribution\s*system|bottled\s*waters?")),
    ("Surface Water", _rx(_SURFACE_WORDS + r"|surface")),
    ("Waste Water (Unsepecified)", _rx(r"wwtps?|stps?|wastewater\s*treatment")),   # only when no river/lake word above
]


# Named standards, checked in order; the first one cited wins. A national adoption of an
# ISO/EN standard ("DIN EN ISO 21675", "NF EN 17892") is reported as the ISO/EN number.
_METHOD_RULES = [
    ("EPA",  re.compile(r"\b(?:US\s*)?EPA\s*(?:Method\s*)?(\d{3,4}(?:\.\d)?)", re.I)),        # EPA 537.1 / 533 / 1633 / 8327
    ("ISO",  re.compile(r"\bISO\s*(\d{4,5}(?:-\d+)?)", re.I)),                       # ISO 21675, ISO 25101
    ("CEN/TS", re.compile(r"\bCEN/TS\s*(\d{4,5}(?:-\d+)?)", re.I)),                  # CEN/TS 15968
    ("EN",   re.compile(r"\bEN\s*(\d{4,5}(?:-\d+)?)", re.I)),                         # EN 17892
    ("DIN",  re.compile(r"\bDIN\s*(\d{5}-\d+)", re.I)),                               # DIN 38407-42, DIN 38414-14
    ("ASTM", re.compile(r"\bASTM\s*(?:Method\s*)?([A-Z]\d{4})", re.I)),              # ASTM D7979, D7968
]
# In-house SPE / LC-MS/MS wording (whole words, so "samples" or "forms" no longer count as "MS")
_LCMS_WORDS = re.compile(r"\b(?:(?:U?H?P|UP)?LC|LC-MS(?:/MS)?|LC[-–]?MS|MS/MS|HRMS|SPE|WAX|Oasis|Orbitrap|"
                         r"Q-?TOF|triple\s*quadrupole|direct\s*injection|chromatograph\w*|spectromet\w*)\b", re.I)


def norm_method(raw: str | None) -> str:
    """Map a paper's method text onto the lab's vocabulary: the cited standard when one is
    named ('EPA 1633', 'ISO 21675', 'EN 17892', 'DIN 38407-42', 'ASTM D7979'),
    'Unnamed_SPE_LCMS_MS' for in-house SPE + LC-MS/MS, else 'Undisclosed'."""
    if not raw or not str(raw).strip():
        return METHOD_UNKNOWN
    s = str(raw)
    for body, rx in _METHOD_RULES:
        m = rx.search(s)
        if m:
            return f"{body} {m.group(1).upper()}"
    if _LCMS_WORDS.search(s):
        return METHOD_UNNAMED
    return METHOD_UNKNOWN
    s = str(raw)
    m = re.search(r"EPA\s*(?:Method\s*)?(\d{3,4}(?:\.\d)?)", s, re.I)
    if m:
        return f"EPA {m.group(1)}"
    if re.search(r"LC|MS|SPE|chromatograph|spectromet", s, re.I):
        return METHOD_UNNAMED
    return METHOD_UNKNOWN


def _skey(name: str) -> str:
    return re.sub(r"[\s_\-()\[\]]+", "", str(name)).upper()


# the model admitting it skipped cells: a detected-only subset biases any model trained on it
_OMITTED = re.compile(r"\b(omitted|for brevity|not (all )?(transcribed|recorded|extracted)|truncated|"
                      r"remaining (rows|samples|values) (were|are) not)\b", re.I)


# ---------- main ----------
def to_rows(extraction: dict, schema: LabSchema, article: str) -> dict:
    """Join sites + measurements into template rows.

    Returns dict(rows=[...], provenance=[...], issues=[...]).
    """
    issues: list[dict] = []
    paper = extraction.get("paper", {})
    period = parse_date(paper.get("sampling_period_text"))

    sites: dict[tuple, dict] = {}
    by_name: dict[str, list[dict]] = defaultdict(list)
    for s in extraction.get("sites", []):
        lat, e1 = parse_coord(s.get("latitude"), "lat")
        lon, e2 = parse_coord(s.get("longitude"), "lon")
        for e in (e1, e2):
            if e:
                issues.append({"level": "warn", "sample": s["sample_name"], "issue": e, "source": s.get("source")})
        if lat is None or lon is None:
            issues.append({"level": "warn", "sample": s["sample_name"], "issue": "site has no coordinates",
                           "source": s.get("source")})
        d = parse_date(s.get("sample_date")) if s.get("sample_date") else period
        rec = dict(name=s["sample_name"], type=norm_sample_type(s.get("sample_type")), lat=lat, lon=lon,
                   year=d["year"] or period["year"], month=d["month"], date=d["date"], time=d.get("time"),
                   depth=s.get("sampling_depth_m"), source=s.get("source"))
        sites[(_skey(s["sample_name"]), rec["type"])] = rec
        by_name[_skey(s["sample_name"])].append(rec)

    rows: dict[tuple, dict] = {}
    prov: list[dict] = []
    unknown_compounds: set[str] = set()
    for m in extraction.get("measurements", []):
        comp = schema.canonical_compound(m["compound"])
        if comp is None:
            unknown_compounds.add(m["compound"])
            continue
        unit, factor = norm_unit(m.get("unit"))
        if unit is None:
            issues.append({"level": "error", "sample": m["sample_name"],
                           "issue": f"unknown unit '{m.get('unit')}' for {m['compound']}", "source": m.get("source")})
            continue
        val, err = norm_value(m["value"], factor)
        if err:
            issues.append({"level": "error", "sample": m["sample_name"], "issue": err, "source": m.get("source")})
            continue
        if val is None:
            continue
        mtype = norm_sample_type(m.get("sample_type"))
        k = _skey(m["sample_name"])
        site = sites.get((k, mtype))
        if site is None:
            cands = by_name.get(k, [])
            site = cands[0] if len(cands) == 1 or (cands and mtype is None) else None
        if site is None:
            issues.append({"level": "warn", "sample": m["sample_name"],
                           "issue": "measurement has no matching site (no coords)", "source": m.get("source")})
            site = dict(name=m["sample_name"], type=mtype, lat=None, lon=None, year=period["year"],
                        month=period["month"], date=None, depth=None, source=None)
        stype = mtype or site["type"]
        rk = (site["name"], stype)
        row = rows.setdefault(rk, {
            "Article (Author et al YYYY)": article,
            "Sample Name": site["name"], "Sample Type": stype,
            "Latitude": site["lat"], "Longitude": site["lon"],
            "Sampling Year": site["year"], "Sampling Month": site["month"],
            "Sample Date (MM/DD/YYY)": site["date"], "Sample Time": site.get("time"),
            "Analysis Method": norm_method(paper.get("analysis_method")),
            "Sampling Depth (m)": site["depth"], "Units": unit,
        })
        if comp in row and row[comp] not in (None, val):
            issues.append({"level": "warn", "sample": site["name"],
                           "issue": f"duplicate {comp}: kept {row[comp]!r}, saw {val!r}", "source": m.get("source")})
            continue
        row[comp] = val
        prov.append({"Sample Name": site["name"], "Sample Type": stype, "Compound": comp,
                     "Value": val, "Raw compound": m["compound"], "Raw value": m["value"],
                     "Raw unit": m.get("unit"), "Source": m.get("source")})

    for c in sorted(unknown_compounds):
        issues.append({"level": "info", "sample": "*",
                       "issue": f"compound '{c}' is not in the lab's 56-compound list; skipped", "source": None})
    for f in extraction.get("flags", []):
        issues.append({"level": "review", "sample": "*", "issue": f, "source": "model flag"})
        if _OMITTED.search(str(f)):
            issues.append({"level": "error", "sample": "*", "source": "extract",
                           "issue": "INCOMPLETE_EXTRACTION: the model says it left table cells out "
                                    f"(\"{str(f)[:120]}\"); re-extract before use"})
    origin = (paper.get("data_origin") or "").lower()
    compiled_hint = any(re.search(r"compiled|studies published|previously published|from the literature|"
                                  r"literature data|from other studies|cited studies", str(f), re.I)
                        for f in extraction.get("flags", []))
    if origin in ("compiled", "modelled"):
        issues.append({"level": "error", "sample": "*", "source": "extract",
                       "issue": f"SECONDARY_DATA: paper reports {origin} values, not its own samples; "
                                "ingesting would duplicate the original studies"})
    elif not origin and compiled_hint:
        issues.append({"level": "error", "sample": "*", "source": "extract",
                       "issue": "SECONDARY_DATA: model flags say these values come from other published studies"})

    out_rows = []
    for row in rows.values():
        out_rows.append({col: row.get(col) for col in schema.columns})
    has_values = {_skey(r["Sample Name"]) for r in out_rows}
    site_list = [{"Sample Name": r["name"], "Sample Type": r["type"], "Latitude": r["lat"], "Longitude": r["lon"],
                  "Sampling Year": r["year"], "Sampling Month": r["month"], "Sample Date (MM/DD/YYY)": r["date"],
                  "Sample Time": r.get("time"), "Has PFAS values": _skey(r["name"]) in has_values, "Source": r["source"]}
                 for r in sites.values()]
    # paper-specific detection limits -> the lab's "LODs" tab (compound, LOD, LOQ)
    lods: dict[str, dict] = {}
    for l in extraction.get("lods", []) or []:
        comp = schema.canonical_compound(l.get("compound", ""))
        if comp is None:
            continue
        unit, factor = norm_unit(l.get("unit"))
        if comp in lods and lods[comp]["Units"] != unit:
            issues.append({"level": "warn", "sample": "*", "source": l.get("source"),
                           "issue": f"two LOD tables for {comp} in different units; kept the first"})
            continue
        rec = lods.setdefault(comp, {"Compound": comp, "LOD_Limit of Detection": None,
                                     "LOQ_Limit of Quantification": None, "Units": unit,
                                     "Sample Type": norm_sample_type(l.get("sample_type")), "Source": l.get("source")})
        for key, col in (("lod", "LOD_Limit of Detection"), ("loq", "LOQ_Limit of Quantification")):
            if l.get(key) not in (None, "") and factor is not None:
                v, err = norm_value(str(l[key]), factor)
                if not err and v is not None:
                    rec[col] = v
    lod_rows = [lods[c] for c in schema.compounds if c in lods]

    # non-detects -> "<limit" from the paper's own limit table (marker kept and flagged when there is none)
    nd_notes: dict[tuple, int] = defaultdict(int)
    replaced: dict[tuple, str] = {}
    for row in out_rows:
        for comp in schema.compounds:
            v = row.get(comp)
            if not (isinstance(v, str) and _ND.match(v)):
                continue
            new, note = nd_to_limit(v, lods.get(comp), row.get("Units"))
            if note:
                nd_notes[(comp, v, note)] += 1
            if new != v:
                row[comp] = new
                replaced[(row["Sample Name"], row["Sample Type"], comp)] = new
    for p in prov:
        new = replaced.get((p["Sample Name"], p["Sample Type"], p["Compound"]))
        if new is not None:
            p["Value"] = new
    for (comp, marker, note), n in sorted(nd_notes.items()):
        issues.append({"level": "review" if note.startswith("written") else "warn", "sample": "*", "source": None,
                       "issue": f"NONDETECT_LIMIT: {n} {comp} non-detect(s) '{marker}': {note}"})

    overview = {
        "analysis_method": norm_method(paper.get("analysis_method")),
        "country": paper.get("country"), "state": paper.get("state_or_region"),
        "sample_years": paper.get("sampling_period_text"),
    }
    from .qc import qc_records
    pub_year = paper.get("year")
    try:
        pub_year = int(pub_year) if pub_year not in (None, "") else None
    except (TypeError, ValueError):
        pub_year = None
    issues.extend(qc_records(out_rows, schema.compounds, prov, lod_rows, pub_year))
    return {"rows": out_rows, "provenance": prov, "issues": issues, "sites": site_list,
            "lods": lod_rows, "overview": overview}
