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
_ND = re.compile(r"^(nd|n\.\s?d\.?|nf|n\.f\.|not (?:detected|found)|b\.?d\.?l?\.?|below (?:the )?detection(?: limit)?|"
                 r"<\s*(m?lod|m?loq|mdl|mql|mrl|rl|dl|ql|ld|lq))$", re.I)
_NQ = re.compile(r"^(nq|n\.q\.?|bql|blq|bloq|not quantified|below (?:the )?quantification(?: limit)?)$", re.I)   # seen, below the LOQ
_MEAN_SD = re.compile(r"^([<>]?\s*\d+(?:[.,]\d+)?)\s*(?:±|\+/-|\+-)\s*\d+(?:[.,]\d+)?$")
_LT = re.compile(r"^[<≤]\s*(\d+(?:\.\d+)?)$")
_GT = re.compile(r"^[>≥]\s*(\d+(?:\.\d+)?)$")
_NUM = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE]-?\d+)?$")

# conversion factor to ng/L (water) or ng/g (solids)
_UNIT = {
    "ng/l": ("ng/L", 1.0), "ngl-1": ("ng/L", 1.0), "ng l-1": ("ng/L", 1.0),
    "pg/l": ("ng/L", 1e-3), "pgl-1": ("ng/L", 1e-3), "pg l-1": ("ng/L", 1e-3),
    "ug/l": ("ng/L", 1e3), "µg/l": ("ng/L", 1e3), "μg/l": ("ng/L", 1e3),
    "ng/ml": ("ng/L", 1e3), "ppt": ("ng/L", 1.0),
    "ng/g": ("ng/g", 1.0), "ng g-1": ("ng/g", 1.0), "pg/g": ("ng/g", 1e-3), "pg g-1": ("ng/g", 1e-3),
    "ng/kg": ("ng/g", 1e-3), "ug/kg": ("ng/g", 1.0), "µg/kg": ("ng/g", 1.0),
}


_BASIS = re.compile(r"[\s,(]*\b(dw|d\.w\.|dry\s*weight|dry\s*wt|ww|w\.w\.|wet\s*weight|wet\s*wt|fw|fresh\s*weight)\b\.?\)?", re.I)


def norm_unit(u: str | None) -> tuple[str | None, float | None]:
    """-> (template unit, factor to it). Solids keep their basis (protocol section 4):
    'ng/g dw', 'ng/g ww', or plain 'ng/g' when the paper gives none."""
    if not u:
        return None, None
    k = u.strip().lower().replace("⁻¹", "-1").replace("−", "-")
    basis = None
    b = _BASIS.search(k)
    if b:
        basis = "dw" if b.group(1).startswith("d") else "ww"
        k = _BASIS.sub("", k)
    k = re.sub(r"\s+", " ", k).strip()
    hit = _UNIT.get(k)
    if hit is None:
        k2 = k.replace(" ", "")
        hit = next((val for key, val in _UNIT.items() if key.replace(" ", "") == k2), None)
    if hit is None:
        return None, None
    unit, factor = hit
    if unit == "ng/g" and basis:
        unit = f"ng/g {basis}"
    return unit, factor


def is_solid_unit(unit: str | None) -> bool:
    return bool(unit) and str(unit).startswith("ng/g")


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
    v = str(raw).strip().replace("−", "-").rstrip("*†‡§ ")   # footnote marks
    m = _MEAN_SD.match(v)
    if m:   # "1.2 ± 0.3": the value printed for that sample, flagged in to_rows
        v = m.group(1)
    if _NQ.match(v):
        return "<LOQ", None
    v, comma_err = _decimal_comma(v)
    if comma_err:
        return None, comma_err
    if v in ("", "-", "—", "–", "/", "NA", "n.a.", "N/A"):
        return None, None
    m = re.fullmatch(r"\(\s*(\d+(?:\.\d+)?)\s*\)", v)
    if m:   # "(0.017)": papers use brackets for values between LOD and LOQ; a detected number, flagged in to_rows
        v = m.group(1)
    if _ND.match(v):
        return ("ND" if v.lower().startswith(("n", "b")) else v.replace(" ", "")), None
    m = _LT.match(v)
    if m:
        return f"<{m.group(1) if factor == 1 else _fmt(float(m.group(1)) * factor)}", None
    m = _GT.match(v)
    if m:
        return f">{m.group(1) if factor == 1 else _fmt(float(m.group(1)) * factor)}", None
    if _NUM.match(v):
        # protocol section 3: keep the printed decimals ("0.380" stays "0.380") when no conversion is needed
        return (v if factor == 1 and "e" not in v.lower() else _fmt_num(float(v) * factor)), None
    return None, f"unparseable value '{raw}'"


def _fmt(x: float) -> str:
    return f"{x:.10g}"


# Non-detects as "<limit" (lab protocol, section 3): the model trained on this data needs the number to use
# the sample. "ND"/"<LOD"/"<MDL" take the compound's LOD (MDL); "<LOQ"/"<MQL"/"<RL" take its LOQ.
_LOQ_MARK = re.compile(r"(loq|mql|mrl|ql|rl)$", re.I)


_NO_UNIT = re.compile(r"^(?:[-–—?]+$|n\.?a\.?$|none\b|unspecified|unknown|unclear|not (?:stated|given|specified|reported|printed))", re.I)


def nd_to_limit(marker: str, lod_rec: dict | None, unit: str | None) -> tuple[str, str | None]:
    """'ND' -> '<0.3' using the paper's limit table (same unit only). Returns (value, note).
    The marker is kept, with a note, when the paper prints no usable limit for that compound."""
    if lod_rec is None:
        return marker, "no limit printed for this compound and matrix"
    if lod_rec.get("Units") != unit:
        return marker, f"limit is in {lod_rec.get('Units')} but the sample is in {unit}"
    lod, loq = lod_rec.get("LOD_Limit of Detection"), lod_rec.get("LOQ_Limit of Quantification")
    want_loq = bool(_LOQ_MARK.search(marker))
    # "<LOQ" may lie anywhere between LOD and LOQ, so "<LOD" would understate it: only the LOQ will do.
    # "ND" with only an LOQ printed is still safely below the LOQ.
    for i, lim in enumerate((loq,) if want_loq else (lod, loq)):
        try:
            lim = float(lim)
        except (TypeError, ValueError):
            continue
        note = None if i == 0 else "written with the LOQ (no LOD printed)"
        return f"<{_fmt(lim)}", note
    return marker, "limit table has no usable value for this compound"


def _iso_part(v):
    """Isomer cell -> ('num', x), ('lt', limit), ('nd', None), or None when not reported."""
    if v is None or str(v).strip() == "":
        return None
    s = str(v).strip()
    m = re.fullmatch(r"<\s*(\d+(?:\.\d+)?)", s)
    if m:
        return ("lt", float(m.group(1)))
    if _ND.match(s):
        return ("nd", None)
    try:
        return ("num", float(s))
    except ValueError:
        return None


# Water quality measured on the same samples (template: pH, TOC (mg/L), DOC (mg/L), Suspended Sediment;
# others become extra columns named with their unit). Values are kept as printed; no PFAS unit conversion.
_WQ = [
    (r"ph", "pH", None),
    (r"toc|total organic carbon", "TOC", "mg/L"),
    (r"doc|dissolved organic carbon", "DOC", "mg/L"),
    (r"tss|ss|spm|suspended (?:sediments?|solids|particulate matter)", "Suspended Sediment", None),
    (r"t|temp|temperature|water temperature", "Temperature", None),
    (r"ec|spc|conductivity|specific conductance|electrical conductivity", "Conductivity", None),
    (r"salinity|sal", "Salinity", None),
    (r"do|dissolved oxygen", "Dissolved oxygen", None),
    (r"turbidity", "Turbidity", None),
]
_WQ = [(re.compile(rf"^(?:{rx})$", re.I), label, unit) for rx, label, unit in _WQ]


def water_quality_column(name: str | None, unit: str | None) -> str | None:
    """'TOC (mg/L)', unit 'mg/L' -> 'TOC (mg/L)'; 'Temperature', '°C' -> 'Temperature (°C)'; PFAS -> None."""
    if not name:
        return None
    m = re.match(r"^\s*(.*?)\s*(?:\(([^)]*)\))?\s*$", str(name))
    base, unit_in_name = m.group(1), m.group(2)
    u = (unit_in_name or unit or "").strip()
    if u and not unit_in_name and norm_unit(u)[1] is not None and norm_unit(u)[1] <= 1:
        u = ""   # ng/L, pg/L, ng/g: the PFAS table's unit, not this parameter's (µg/L, mg/L are kept)
    for rx, label, template_unit in _WQ:
        if rx.match(base.strip()):
            if label == "pH":
                return "pH"
            if template_unit:
                ok = not u or re.fullmatch(r"mg\s*(?:c\s*)?/\s*l|mg\s*c?\s*l-1|ppm", u, re.I)
                return f"{label} ({template_unit})" if ok else f"{label} ({u})"
            if label == "Suspended Sediment":
                return "Suspended Sediment" if not u else f"Suspended Sediment ({u})"
            return f"{label} ({u})" if u else label
    return None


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
    if re.fullmatch(r"-?\d{1,3}\.\d+|-?\d{1,3}", s):
        val = float(s)
        lim = 90 if axis == "lat" else 180
        return (val, None) if abs(val) <= lim else (None, f"{axis} out of range '{raw}'")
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


_SLASH_DATE = re.compile(r"(\d{1,2})[./](\d{1,2})[./]((?:19|20)\d{2})(?:\s+\d{1,2}:\d{2})?")


def date_order(raws) -> str | None:
    """'dmy' or 'mdy' when the paper's own dates settle it (one part above 12), None when they do not or disagree."""
    votes = set()
    for raw in raws:
        m = _SLASH_DATE.fullmatch(str(raw or "").strip())
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a > 12 >= b:
                votes.add("dmy")
            elif b > 12 >= a:
                votes.add("mdy")
    return votes.pop() if len(votes) == 1 else None


def parse_date(raw: str | None, order: str | None = None) -> dict:
    """-> {'year','month','date'} with date as M/D/YYYY when a full date exists.
    order: the paper's day/month order from date_order(), used for dates that read both ways."""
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
    # a/b/YYYY: protocol section 8 says check MM/DD vs DD/MM. A part above 12 settles it; otherwise
    # MM/DD is assumed and the row is flagged so the reader checks it against the text.
    m = _SLASH_DATE.fullmatch(s)
    if m:
        a, b, y = map(int, m.groups())
        if a > 12 and b <= 12:
            a, b, note = b, a, f"date '{s}' read as DD/MM/YYYY (first part > 12)"
        elif a <= 12 and b <= 12 and order:
            a, b, note = (b, a, None) if order == "dmy" else (a, b, None)
        elif a <= 12 and b <= 12 and a != b:
            note = f"date '{s}' read as MM/DD/YYYY; could be DD/MM, check the text"
        else:
            note = None
        if a <= 12 and b <= 31:
            return {"year": y, "month": a, "date": f"{a}/{b}/{y}", "time": out["time"], "note": note}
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
    ("Waste Water Effluent", re.compile(rf"^(?!.*\b(?:{_SURFACE_WORDS})\b).*\b(?:effluents?|outfalls?|"
                                        r"treated\s*waste\s*waters?|discharges?)\b", re.I)),
    ("Waste Water Influent", re.compile(rf"^(?!.*\b(?:{_SURFACE_WORDS})\b).*\b(?:influents?|raw\s*sewage|"
                                        r"raw\s*waste\s*waters?|untreated\s*waste\s*waters?)\b", re.I)),
    ("Waste Water (Unsepecified)", re.compile(rf"^(?!.*\b(?:{_SURFACE_WORDS})\b).*\b(?:sewage|"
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


def _skey(name: str) -> str:
    return re.sub(r"[\s_\-()\[\]]+", "", str(name)).upper()


# the model admitting it skipped cells: a detected-only subset biases any model trained on it
_OMITTED = re.compile(r"\b(for brevity|(output|response|extraction) (was )?truncated|remaining (rows|samples|values) (were|are) not|"
                      r"(values|cells|rows|samples|concentrations|non-?detects)\b[^.;]{0,40}\b(omitted|not (all )?"
                      r"(transcribed|recorded|extracted))|(omitted|did not (transcribe|record|extract))\b[^.;]{0,40}"
                      r"\b(values|cells|rows|samples|concentrations|non-?detects))\b", re.I)


# ---------- main ----------
def to_rows(extraction: dict, schema: LabSchema, article: str) -> dict:
    """Join sites + measurements into template rows.

    Returns dict(rows=[...], provenance=[...], issues=[...]).
    """
    issues: list[dict] = []
    paper = extraction.get("paper", {})
    article = re.sub(r"\s+", "_", str(article).strip())   # protocol section 1: Author_et_al_YYYY
    period = parse_date(paper.get("sampling_period_text"))
    china = bool(re.search(r"\bchina\b|\bPRC\b", str(paper.get("country") or ""), re.I))

    order = date_order(s.get("sample_date") for s in extraction.get("sites", []))
    if order == "dmy":   # one note per paper; the dates agree with each other
        issues.append({"level": "review", "sample": "*", "source": None,
                       "issue": "DATE_FORMAT: dates read as DD/MM/YYYY (at least one has a first part above 12)"})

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
        d = parse_date(s.get("sample_date"), order) if s.get("sample_date") else period
        if d.get("note") and order is None:
            issues.append({"level": "review", "sample": s["sample_name"], "issue": f"DATE_FORMAT: {d['note']}",
                           "source": s.get("source")})
        rec = dict(name=s["sample_name"], type=norm_sample_type(s.get("sample_type")), lat=lat, lon=lon,
                   year=d["year"] or period["year"], month=d["month"], date=d["date"], time=d.get("time"),
                   depth=s.get("sampling_depth_m"), source=s.get("source"), water_body=s.get("water_body"))
        sites[(_skey(s["sample_name"]), rec["type"])] = rec
        by_name[_skey(s["sample_name"])].append(rec)

    rows: dict[tuple, dict] = {}
    prov: list[dict] = []
    unknown_compounds: set[str] = set()
    bracketed: dict[str, int] = defaultdict(int)
    mean_sd: dict[str, int] = defaultdict(int)
    extra_cols: list[str] = []   # protocol section 2: compounds not in the template, after Suspended Sediment
    wq_values: list[tuple[dict, str]] = []
    for m in extraction.get("measurements", []):
        wq_col = None if schema.canonical_compound(m["compound"]) else water_quality_column(m["compound"], m.get("unit"))
        if wq_col:
            wq_values.append((m, wq_col))
            continue
        comp = schema.canonical_compound(m["compound"])
        if comp is None:
            comp = re.sub(r"\s+", " ", str(m["compound"]).strip())
            if not comp or comp in schema.columns:
                continue
            unknown_compounds.add(comp)
            if comp not in extra_cols:
                extra_cols.append(comp)
        unit, factor = norm_unit(m.get("unit"))
        if unit is None:
            issues.append({"level": "error", "sample": m["sample_name"],
                           "issue": f"unknown unit '{m.get('unit')}' for {m['compound']}", "source": m.get("source")})
            continue
        val, err = norm_value(m["value"], factor)
        if not err and re.fullmatch(r"\(\s*[\d.]+\s*\)", str(m["value"]).strip()):
            bracketed[comp] += 1
        if not err and _MEAN_SD.match(str(m["value"]).strip()):
            mean_sd[comp] += 1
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
                        month=period["month"], date=None, depth=None, source=None, water_body=None)
        stype = mtype or site["type"]
        rk = (site["name"], stype)
        row = rows.setdefault(rk, {
            "Article (Author et al YYYY)": article,
            "Sample Name": site["name"], "Sample Type": stype,
            "Latitude": site["lat"], "Longitude": site["lon"],
            "Sampling Year": site["year"], "Sampling Month": site["month"],
            "Sample Date (MM/DD/YYY)": site["date"], "Sample Time": site.get("time"),
            "Analysis Method": norm_method(paper.get("analysis_method")),
            "Sampling Depth (m)": site["depth"], "Units": unit, "Water Body": site.get("water_body"),
        })
        if row["Units"] != unit:   # protocol section 4: one unit per row
            issues.append({"level": "error", "sample": site["name"], "source": m.get("source"),
                           "issue": f"UNIT_MIX: {comp} is in {unit} but the row is in {row['Units']}; value not written"})
            continue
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
                       "issue": f"compound '{c}' is not in the template; kept as an extra column", "source": None})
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

    # isomers (protocol section 2), when the paper gives no total; the isomer columns stay as extra columns:
    #   both numbers -> sum;  one number, other censored -> the number (true total lies between it and
    #   number + limit);  both "<limit" -> "<" sum of limits;  otherwise (an isomer missing, or bare ND) -> as below
    lin_rx = re.compile(r"(?:l|lin|n)[-_ ](.+)|(.+?)\s*\((?:l|lin|linear)\)|linear\s+(.+)", re.I)
    br_rx = re.compile(r"(?:br|b)[-_ ](.+)|(.+?)\s*\((?:br|branched)\)|branched\s+(.+)", re.I)
    pairs: dict[str, dict] = defaultdict(dict)
    for c in extra_cols:
        for kind, rx in (("lin", lin_rx), ("br", br_rx)):
            mm = rx.fullmatch(c)
            if mm:
                total = schema.canonical_compound(next(g for g in mm.groups() if g))
                if total:
                    pairs[total][kind] = c
    summed: dict[str, int] = defaultdict(int)
    one_censored: dict[str, int] = defaultdict(int)
    both_censored: dict[str, int] = defaultdict(int)
    blank: dict[str, int] = defaultdict(int)
    for row in rows.values():
        for total, pc in pairs.items():
            lin, br = pc.get("lin"), pc.get("br")
            if not lin or not br or row.get(total) not in (None, ""):
                continue
            a, b = _iso_part(row.get(lin)), _iso_part(row.get(br))
            if a is None or b is None:   # an isomer not reported for this sample: no total
                if row.get(lin) not in (None, "") or row.get(br) not in (None, ""):
                    blank[total] += 1
                continue
            (ka, va), (kb, vb) = a, b
            if ka == kb == "num":
                row[total] = _fmt_num(va + vb)
                summed[total] += 1
            elif "num" in (ka, kb):
                row[total] = _fmt_num(va if ka == "num" else vb)
                one_censored[total] += 1
            elif ka == kb == "lt":
                row[total] = f"<{_fmt(va + vb)}"
                both_censored[total] += 1
            else:                         # bare ND with no limit on at least one side
                row[total] = "ND"
                both_censored[total] += 1
    for total, pc in sorted(pairs.items()):   # one note per compound, not one per row
        if summed[total] or one_censored[total] or both_censored[total] or blank[total]:
            issues.append({"level": "review", "sample": "*", "source": None,
                           "issue": f"ISOMERS: {total} from {pc.get('lin')} + {pc.get('br')}: summed in {summed[total]} rows, "
                                    f"detected isomer only (other below its limit) in {one_censored[total]}, "
                                    f"both censored in {both_censored[total]}, left blank in {blank[total]} "
                                    "(an isomer not reported)"})
    if mean_sd:
        issues.append({"level": "review", "sample": "*", "source": None,
                       "issue": f"MEAN_SD: {sum(mean_sd.values())} value(s) printed as mean ± sd; the mean was entered, "
                                "check that it is replicates of one sample and not an average over sites"})
    for comp, n in sorted(bracketed.items()):
        issues.append({"level": "review", "sample": "*", "source": None,
                       "issue": f"BRACKETED: {n} {comp} value(s) printed in brackets (usually between LOD and LOQ); "
                                "entered as the number, check the paper's footnote"})

    # water quality goes onto the PFAS rows of the same sample (it has no PFAS unit of its own)
    wq_cols: list[str] = []
    wq_orphans = 0
    for m, col in wq_values:
        k, mtype = _skey(m["sample_name"]), norm_sample_type(m.get("sample_type"))
        targets = [r for (name, t), r in rows.items() if _skey(name) == k and (mtype is None or t == mtype)]
        if not targets:
            wq_orphans += 1
            continue
        v = str(m.get("value", "")).strip()
        if v in ("", "-", "—", "NA", "n.a."):
            continue
        for r in targets:
            r[col] = v
        if col not in schema.columns and col not in wq_cols:
            wq_cols.append(col)
    if wq_values:
        issues.append({"level": "info", "sample": "*", "source": None,
                       "issue": f"WATER_QUALITY: {len(wq_values) - wq_orphans} values kept "
                                f"({', '.join(sorted({c for _, c in wq_values}))})"
                                + (f"; {wq_orphans} for samples without PFAS values not kept" if wq_orphans else "")})
    out_cols = list(schema.columns) + ["Water Body"] + wq_cols + extra_cols
    n_china = sum(1 for r in rows.values() if r.get("Latitude") is not None) if china else 0
    if n_china:   # one note per paper, not one per row
        issues.append({"level": "review", "sample": "*", "source": None,
                       "issue": f"GCJ02: {n_china} China rows; coordinates entered as published, check for GCJ-02"})
    out_rows = []
    for row in rows.values():
        out_rows.append({col: row.get(col) for col in out_cols})
        if row.get("Sample Type") == "Other":
            issues.append({"level": "review", "sample": row["Sample Name"], "source": None,
                           "issue": "OTHER_MATRIX: sample type is Other (e.g. SPM, pore water, sludge); "
                                    "protocol section 5 keeps these on their own sheet, not in the template"})

    has_values = {_skey(r["Sample Name"]) for r in out_rows}
    site_list = [{"Sample Name": r["name"], "Sample Type": r["type"], "Latitude": r["lat"], "Longitude": r["lon"],
                  "Sampling Year": r["year"], "Sampling Month": r["month"], "Sample Date (MM/DD/YYY)": r["date"],
                  "Sample Time": r.get("time"), "Has PFAS values": _skey(r["name"]) in has_values, "Source": r["source"]}
                 for r in sites.values()]
    # paper-specific detection limits -> the lab's "LODs" tab (compound, LOD, LOQ)
    # protocol section 3: the limit must match the compound AND the matrix; raw values are kept as reported
    lods: dict[tuple, dict] = {}
    sample_units = {r["Units"] for r in out_rows if r.get("Units")}
    limit_unit_assumed: set[str] = set()
    limit_unit_unknown: dict[str, set] = defaultdict(set)
    for l in extraction.get("lods", []) or []:
        comp = schema.canonical_compound(l.get("compound", ""))
        if comp is None:
            continue
        unit, factor = norm_unit(l.get("unit"))
        stated = str(l.get("unit") or "").strip()
        if unit is None and stated and not _NO_UNIT.match(stated):   # a unit we cannot convert ("pg", "µg F/L"): never guess
            limit_unit_unknown[stated].add(comp)
            continue
        if unit is None and len(sample_units) == 1:   # table without its own unit: use the paper's one unit
            unit, factor = next(iter(sample_units)), 1.0
            limit_unit_assumed.add(str(l.get("compound")))
        ltype = norm_sample_type(l.get("sample_type"))
        key = (comp, ltype)
        if key in lods and lods[key]["Units"] != unit:
            issues.append({"level": "warn", "sample": "*", "source": l.get("source"),
                           "issue": f"two LOD tables for {comp} ({ltype or 'no matrix'}) in different units; kept the first"})
            continue
        rec = lods.setdefault(key, {"Compound": comp, "LOD_Limit of Detection": None,
                                    "LOQ_Limit of Quantification": None, "Units": unit,
                                    "Sample Type": ltype, "Source": l.get("source"),
                                    "LOD as reported": l.get("lod"), "LOQ as reported": l.get("loq"),
                                    "Unit as reported": l.get("unit")})
        for key, col in (("lod", "LOD_Limit of Detection"), ("loq", "LOQ_Limit of Quantification")):
            if l.get(key) not in (None, "") and factor is not None:
                v, err = norm_value(str(l[key]), factor)
                if not err and v is not None:
                    rec[col] = v
    for stated, comps in sorted(limit_unit_unknown.items()):
        issues.append({"level": "warn", "sample": "*", "source": None,
                       "issue": f"LIMIT_UNIT_UNKNOWN: limits for {', '.join(sorted(comps))} are in '{stated}', "
                                "which cannot be converted; not used"})
    if limit_unit_assumed:
        issues.append({"level": "review", "sample": "*", "source": None,
                       "issue": f"LIMIT_UNIT_ASSUMED: limits table gives no unit; read in {next(iter(sample_units))}, "
                                f"the unit of every sample ({len(limit_unit_assumed)} compounds); check the table caption"})
    lod_rows = sorted(lods.values(), key=lambda r: (schema.compounds.index(r["Compound"]), str(r["Sample Type"])))

    def limit_for(comp, stype, unit):
        """Same matrix first; a table with no matrix applies to all samples in its unit."""
        for key in ((comp, stype), (comp, None)):
            if key in lods:
                return lods[key]
        same_unit = [r for (c, _), r in lods.items() if c == comp and r["Units"] == unit]
        return same_unit[0] if len(same_unit) == 1 else None

    # non-detects -> "<limit" from the paper's own limit table (marker kept and flagged when there is none)
    nd_notes: dict[tuple, int] = defaultdict(int)
    replaced: dict[tuple, str] = {}
    for row in out_rows:
        for comp in list(schema.compounds) + extra_cols:
            v = row.get(comp)
            if not (isinstance(v, str) and _ND.match(v)):
                continue
            new, note = nd_to_limit(v, limit_for(comp, row.get("Sample Type"), row.get("Units")), row.get("Units"))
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
            "lods": lod_rows, "overview": overview, "columns": out_cols}
