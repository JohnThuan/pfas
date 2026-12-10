"""Deterministic checks on normalized rows.

These do not decide that a published number is scientifically true. They
catch records that should not be pasted into the global database until a
person looks at them: unit/matrix contradictions, failed unit conversion,
concentrations outside ranges reported for that matrix, zeros standing in
for non-detects, detection-limit violations, null-island coordinates,
sampling years after the paper, and blank or summary rows.
"""
from __future__ import annotations

import re

# ng/L for aqueous matrices, ng/g for solids. "Other" is not checked for
# matrix because the paper's medium was not mapped.
_AQUEOUS = {
    "Surface Water", "Ground Water", "Tap Water", "Ocean_Marine_or_Sea",
    "Rain Water", "Snow", "Waste Water (Unsepecified)", "Waste Water Effluent", "Waste Water Influent",
    "Landfill Leachate",
}
_IMPACTED = {"Waste Water (Unsepecified)", "Waste Water Effluent", "Waste Water Influent", "Landfill Leachate"}
_SOLIDS = {"Sediment or Soil", "Fish Tissue"}

# (warn above, reject above), in the row's normalized unit.
# Ambient water above 10 µg/L (10,000 ng/L) is a hotspot and needs a look.
# Above 1 mg/L (1e6 ng/L) is outside environmental monitoring and is almost
# always a unit that was not converted. Wastewater and leachate run higher.
# Solids above 10 µg/g need a look; above 1 mg/g does not survive as a
# monitoring result.
_LIMITS = {
    ("ambient", "ng/L"): (10_000, 1_000_000),
    ("impacted", "ng/L"): (1_000_000, 100_000_000),
    ("solid", "ng/g"): (10_000, 1_000_000),
}

_SUMMARY = {"mean", "average", "avg", "median", "minimum", "maximum", "stdev"}
_BLANK = re.compile(
    r"\b(field blank|trip blank|method blank|procedural blank|blank|spike|spiked|crm|srm)\b",
    re.I,
)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_SUMMARY_SRC = re.compile(r"\b(minimum|maximum|min|max|mean|median|average|range)\b", re.I)
_FIGURE_SRC = re.compile(r"\b(fig\.?|figure)\s*\d", re.I)


def paper_year_from_article(article) -> int | None:
    years = _YEAR.findall(str(article or ""))
    return int(years[-1]) if years else None


def _num(v):
    """Parsed number, or None for blanks and censored text (ND, <LOQ, <0.05)."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "")
    if not s or s.startswith("<") or re.fullmatch(r"(nd|nf|n\.d\.?|bdl|not detected)", s, re.I):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _year(v) -> int | None:
    if v is None or str(v).strip() == "":
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        found = _YEAR.findall(str(v))
        return int(found[-1]) if found else None


def _coord(v):
    if v is None or str(v).strip() == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _issue(level: str, sample, text: str) -> dict:
    return {"level": level, "sample": sample or "*", "issue": text, "source": "qc"}


def _band(sample_type: str | None, unit: str | None):
    if unit == "ng/L":
        kind = "impacted" if sample_type in _IMPACTED else "ambient"
        return _LIMITS[(kind, "ng/L")]
    if unit == "ng/g" and (sample_type in _SOLIDS or sample_type not in _AQUEOUS):
        return _LIMITS[("solid", "ng/g")]
    return None


def qc_records(rows: list[dict], compounds, provenance: list[dict] | None = None,
               lods: list[dict] | None = None, paper_year: int | None = None) -> list[dict]:
    """Issues in the same shape as normalize.py: level, sample, issue, source."""
    issues: list[dict] = []
    compounds = list(compounds)
    pub = paper_year or paper_year_from_article((rows[0].get("Article (Author et al YYYY)") if rows else None))

    lod_index: dict[tuple, float] = {}
    for rec in lods or []:
        lod = _num(rec.get("LOD_Limit of Detection", rec.get("lod")))
        if lod is None:
            continue
        comp = rec.get("Compound") or rec.get("compound")
        st = rec.get("Sample Type") or rec.get("sample_type") or None
        if comp:
            lod_index[(comp, st or None)] = lod

    for row in rows:
        name = row.get("Sample Name") or "*"
        stype = row.get("Sample Type") or ""
        unit = (row.get("Units") or "").strip()
        unit = "ng/g" if unit.startswith("ng/g") else unit   # 'ng/g dw' / 'ng/g ww' checked as solids
        tokens = {t.lower() for t in re.split(r"[\s_\-./]+", str(name)) if t}
        if tokens & _SUMMARY or str(name).strip().lower() in {"min", "max", "sum", "total"}:
            issues.append(_issue("error", name, f"QC_SUMMARY: '{name}' looks like a summary row, not a sample"))
        if _BLANK.search(str(name)):
            issues.append(_issue("error", name, f"QC_BLANK: '{name}' looks like a blank or spike, not an environmental sample"))

        lat, lon = _coord(row.get("Latitude")), _coord(row.get("Longitude"))
        if lat == 0 and lon == 0:
            issues.append(_issue("error", name, "QC_NULL_ISLAND: coordinates are 0, 0"))
        elif (lat == 0 and lon not in (None, 0)) or (lon == 0 and lat not in (None, 0)):
            issues.append(_issue("warn", name, f"QC_AXIS_ZERO: one coordinate is 0 ({lat}, {lon})"))

        sy = _year(row.get("Sampling Year"))
        if sy is not None and (sy < 1950 or (pub is not None and sy > pub)):
            issues.append(_issue(
                "error", name,
                f"QC_YEAR: sampling year {sy} is outside the paper"
                + (f" ({pub})" if pub else "")))
        elif sy is not None and sy < 1980:
            issues.append(_issue("warn", name, f"QC_YEAR: sampling year {sy} is before routine PFAS monitoring"))

        matrix_bad = (stype in _AQUEOUS and unit == "ng/g") or (stype in _SOLIDS and unit == "ng/L")
        if stype in _AQUEOUS and unit == "ng/g":
            issues.append(_issue("error", name, f"QC_UNIT_MATRIX: {stype} stored as ng/g; aqueous samples belong in ng/L"))
        elif stype in _SOLIDS and unit == "ng/L":
            issues.append(_issue("error", name, f"QC_UNIT_MATRIX: {stype} stored as ng/L; solids belong in ng/g"))

        nums = []
        for comp in compounds:
            val = _num(row.get(comp))
            if val is None:
                continue
            nums.append(val)
            if val < 0:
                issues.append(_issue("error", name, f"QC_NEGATIVE: {comp}={val}"))
                continue
            if val == 0:
                issues.append(_issue("warn", name, f"QC_ZERO: {comp}=0; confirm this is not a non-detect coded as zero"))
                continue
            band = None if matrix_bad else _band(stype, unit)
            if band is not None:
                warn_at, bad_at = band
                if val >= bad_at:
                    issues.append(_issue(
                        "error", name,
                        f"QC_IMPOSSIBLE: {comp}={val:g} {unit or '?'} is above {bad_at:g}; likely a unit error"))
                elif val >= warn_at:
                    issues.append(_issue(
                        "warn", name,
                        f"QC_IMPLAUSIBLE: {comp}={val:g} {unit or '?'} is above {warn_at:g} for {stype or 'this matrix'}"))
            lod = lod_index.get((comp, stype or None), lod_index.get((comp, None)))
            if lod is not None and val + max(0.02 * abs(lod), 5e-4) < lod:
                if lod > 0 and val * 100 < lod:
                    issues.append(_issue(
                        "error", name,
                        f"QC_LOD_SCALE: {comp}={val:g} is more than 100x below the stated LOD {lod:g}; "
                        "the LOD and the value are probably not in the same unit"))
                else:
                    issues.append(_issue(
                        "warn", name,
                        f"QC_BELOW_LOD: {comp}={val:g} is below the stated LOD {lod:g}"))
        if len(nums) >= 5 and len(set(nums)) == 1:
            issues.append(_issue(
                "warn", name,
                f"QC_REPEATED: {len(nums)} compounds share the value {nums[0]:g}; check for a copied cell"))
        if nums and not unit:
            issues.append(_issue("error", name, "QC_NO_UNIT: concentrations are present but Units is blank"))

    from .normalize import norm_unit
    for p in provenance or []:
        src = str(p.get("Source") or "")
        if p.get("Grounded") == "not_found":   # noqa: protocol section 10 spot check, automated
            issues.append(_issue(
                "error", p.get("Sample Name"),
                f"QC_UNGROUNDED: {p.get('Compound')}={p.get('Raw value')} does not occur in the paper text"))
        if _SUMMARY_SRC.search(src):
            issues.append(_issue(
                "error", p.get("Sample Name"),
                f"QC_SUMMARY_SOURCE: {p.get('Compound')} comes from '{src}', a summary statistic, not a sample"))
        elif _FIGURE_SRC.search(src) and p.get("Grounded") not in ("cited", "elsewhere"):
            issues.append(_issue(
                "warn", p.get("Sample Name"),
                f"QC_FIGURE_SOURCE: {p.get('Compound')} cited to a figure ('{src}'); confirm it is a printed label"))
        raw, stored = _num(p.get("Raw value")), _num(p.get("Value"))
        if raw is None or stored is None:
            continue
        canon, factor = norm_unit(p.get("Raw unit"))
        if factor is None:
            continue
        expected = raw * factor
        tol = max(0.02 * abs(expected), 0.005)
        if abs(stored - expected) > tol:
            issues.append(_issue(
                "error", p.get("Sample Name"),
                f"QC_UNIT_CONVERSION: {p.get('Compound')} raw {p.get('Raw value')} {p.get('Raw unit')} "
                f"should be {expected:.6g} {canon}, stored {stored:g}"))
    return issues
