"""Research-readiness audit for model ingestion.

This does not decide scientific truth. It catches records that should not be
fed to the global model before a human reviews missing coordinates, dates,
provenance, SI access, and extraction flags.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from .schema import LabSchema


HARD_BLOCKERS = (
    "NO_SI_PROVIDED",
    "max_tokens",
    "conflict",
    "needs checking",
    "not provided",
    "missing SI",
)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _has_value(v) -> bool:
    return v not in (None, "")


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
            "reasons": "; ".join(dict.fromkeys(reasons)),
        })
    return rows
