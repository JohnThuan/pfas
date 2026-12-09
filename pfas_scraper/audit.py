"""Research-readiness audit for model ingestion.

This does not decide scientific truth. It catches records that should not be
fed to the global model before a human reviews missing coordinates, dates,
provenance, SI access, and extraction flags.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from .qc import qc_records
from .schema import LabSchema


# Phrases that mean the file is not safe to ingest. Ordinary review notes
# ("dates are not provided", "needs checking") stay LIMITED; they are not
# blockers on their own.
HARD_BLOCKERS = (
    "NO_SI_PROVIDED",
    "max_tokens",
    "conflict",
    "missing SI",
    "QC_UNIT_MATRIX",
    "QC_UNIT_CONVERSION",
    "QC_IMPOSSIBLE",
    "QC_NEGATIVE",
    "QC_NULL_ISLAND",
    "QC_NO_UNIT",
    "QC_LOD_SCALE",
    "SECONDARY_DATA",
    "INCOMPLETE_EXTRACTION",
    "TABLE_MAP_FAILED",
)
# A unit or scale error means the whole table was read in the wrong unit, so the
# paper is blocked. Other QC errors (a blank, a summary row, one ungrounded value)
# remove only that row in build.py, unless too many values fail grounding.
PAPER_LEVEL_QC = {"QC_UNIT_MATRIX", "QC_UNIT_CONVERSION", "QC_IMPOSSIBLE", "QC_NEGATIVE", "QC_NO_UNIT",
                  "QC_LOD_SCALE"}
MAX_UNGROUNDED_FRACTION = 0.05


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _has_value(v) -> bool:
    return v not in (None, "")


def collect_qc(out_dir: Path, schema: LabSchema) -> list[dict]:
    """Re-check saved CSVs. Works on extractions that predate qc.py."""
    out_dir = Path(out_dir)
    findings: list[dict] = []
    for data_path in sorted(out_dir.glob("*_PFASDATA.csv")):
        paper = data_path.name.removesuffix("_PFASDATA.csv")
        if paper == "ALL_PAPERS":
            continue
        data = _read_csv(data_path)
        for issue in qc_records(data, schema.compounds, _read_csv(out_dir / f"{paper}_provenance.csv"),
                                _read_csv(out_dir / f"{paper}_LODs.csv")):
            findings.append({"paper": paper, **issue})
    return findings


def audit_output(out_dir: Path, schema: LabSchema) -> list[dict]:
    out_dir = Path(out_dir)
    rows: list[dict] = []
    for data_path in sorted(out_dir.glob("*_PFASDATA.csv")):
        paper = data_path.name.removesuffix("_PFASDATA.csv")
        if paper == "ALL_PAPERS":
            continue
        data = _read_csv(data_path)
        issues = _read_csv(out_dir / f"{paper}_issues.csv")
        provenance = _read_csv(out_dir / f"{paper}_provenance.csv")

        n_rows = len(data)
        n_values = sum(1 for r in data for c in schema.compounds if _has_value(r.get(c)))
        rows_with_coords = sum(1 for r in data if _has_value(r.get("Latitude")) and _has_value(r.get("Longitude")))
        rows_with_full_date = sum(1 for r in data if _has_value(r.get("Sample Date (MM/DD/YYY)")))
        rows_with_year = sum(1 for r in data if _has_value(r.get("Sampling Year")))
        prov_sources = sum(1 for r in provenance if _has_value(r.get("Source")))

        reasons: list[str] = []
        status = "READY"
        if n_rows == 0 or n_values == 0:
            status = "BLOCKED"
            reasons.append("no extracted rows/values")
        if n_rows and rows_with_coords < n_rows:
            status = "LIMITED" if status == "READY" else status
            reasons.append(f"missing coordinates for {n_rows - rows_with_coords}/{n_rows} rows")
        if n_rows and rows_with_full_date == 0:
            status = "LIMITED" if status == "READY" else status
            reasons.append("no exact sampling dates")
        elif n_rows and rows_with_year < n_rows:
            status = "LIMITED" if status == "READY" else status
            reasons.append(f"missing sampling year for {n_rows - rows_with_year}/{n_rows} rows")
        if provenance and prov_sources < len(provenance):
            status = "LIMITED" if status == "READY" else status
            reasons.append("some provenance rows lack sources")
        if n_values and len(provenance) < n_values:
            status = "LIMITED" if status == "READY" else status
            reasons.append(f"provenance rows {len(provenance)} < extracted values {n_values}")

        qc = qc_records(data, schema.compounds, provenance, _read_csv(out_dir / f"{paper}_LODs.csv"))
        qc_errors = [q for q in qc if q["level"] == "error"]
        qc_warns = [q for q in qc if q["level"] == "warn"]
        codes = {q["issue"].split(":", 1)[0] for q in qc_errors}
        ungrounded = sum(1 for p in provenance if p.get("Grounded") == "not_found")
        checked = sum(1 for p in provenance if p.get("Grounded") in ("cited", "elsewhere", "not_found"))
        if codes & PAPER_LEVEL_QC:
            status = "BLOCKED"
            reasons.append("QC errors: " + ",".join(sorted(codes & PAPER_LEVEL_QC)))
        elif checked and ungrounded / checked > MAX_UNGROUNDED_FRACTION:
            status = "BLOCKED"
            reasons.append(f"{ungrounded}/{checked} values not found in the paper text")
        elif codes or qc_warns:
            status = "LIMITED" if status == "READY" else status
            if codes:
                reasons.append("row-level QC errors (rows dropped in build): " + ",".join(sorted(codes)))
            if qc_warns:
                reasons.append(f"{len(qc_warns)} QC warnings")

        issue_text = " | ".join(i.get("issue", "") for i in issues)
        if any(re.search(re.escape(term), issue_text, re.I) for term in HARD_BLOCKERS):
            status = "BLOCKED"
            reasons.append("hard review flag in issues file")
        elif any(i.get("level") in ("review", "error") for i in issues):
            status = "LIMITED" if status == "READY" else status
            reasons.append("human review flags present")

        rows.append({
            "paper": paper,
            "status": status,
            "rows": n_rows,
            "rows_with_coords": rows_with_coords,
            "rows_with_full_date": rows_with_full_date,
            "values": n_values,
            "provenance_rows": len(provenance),
            "review_items": sum(1 for i in issues if i.get("level") in ("review", "error")),
            "qc_errors": len(qc_errors),
            "qc_warnings": len(qc_warns),
            "reasons": "; ".join(dict.fromkeys(reasons)),
        })
    return rows
