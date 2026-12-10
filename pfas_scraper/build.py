"""Merge per-paper outputs into one global, model-ready dataset.

Inclusion is strict and every exclusion is written down:

  paper level   audit status must be READY or LIMITED (BLOCKED papers are out)
  row level     no error-level QC finding for that sample; coordinates and a
                sampling year present (the global model needs both)
  value level   grounded in the paper text (or censored text such as ND)
  duplicates    the same site/date/values reported by two papers is kept once;
                re-reported data would otherwise be double-counted in training

Outputs (in --dest):
  GLOBAL_PFAS_wide.csv     lab template columns + DOI, paper status, QC warnings
  GLOBAL_PFAS_long.csv     one row per sample x compound: value, censoring flag,
                           censoring limit, unit, coordinates, date, source, grounding
  excluded_rows.csv        every row left out and why
  dataset_card.json        counts, coverage and the rules above
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .audit import _read_csv, audit_output
from .qc import qc_records
from .schema import LabSchema

_CENS = re.compile(r"^\s*(<|≤|>|≥)\s*([\d.]+)")


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _key(row: dict, compounds) -> tuple | None:
    lat, lon = _f(row.get("Latitude")), _f(row.get("Longitude"))
    if lat is None or lon is None:
        return None
    vals = tuple(str(row.get(c) or "") for c in compounds if row.get(c) not in (None, ""))
    if len(vals) < 2:
        return None
    return (round(lat, 3), round(lon, 3), str(row.get("Sampling Year") or ""), row.get("Sample Type"), vals)


def _overview(out_dir: Path) -> dict[str, dict]:
    return {r["Article (Author et al YYYY)"]: r for r in _read_csv(out_dir / "data_overview.csv")}


def build(out_dirs: list[Path], schema: LabSchema, dest: Path, statuses=("READY", "LIMITED"),
          require_coords: bool = True, require_year: bool = True) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    compounds = list(schema.compounds)
    wide, long_rows, excluded = [], [], []
    seen: dict[tuple, str] = {}
    papers_in, papers_status = set(), Counter()

    for out_dir in out_dirs:
        out_dir = Path(out_dir)
        audit = {a["paper"]: a for a in audit_output(out_dir, schema)}
        overview = _overview(out_dir)
        for paper, a in sorted(audit.items()):
            papers_status[a["status"]] += 1
            data = _read_csv(out_dir / f"{paper}_PFASDATA.csv")
            if a["status"] not in statuses:
                for r in data:
                    excluded.append({"paper": paper, "sample": r.get("Sample Name"),
                                     "reason": f"paper {a['status']}: {a['reasons']}"})
                continue
            prov = _read_csv(out_dir / f"{paper}_provenance.csv")
            lods = _read_csv(out_dir / f"{paper}_LODs.csv")
            qc = qc_records(data, compounds, prov, lods)
            row_errors = defaultdict(list)
            row_warns = defaultdict(list)
            for q in qc:
                (row_errors if q["level"] == "error" else row_warns)[q["sample"]].append(q["issue"].split(":")[0])
            ov = overview.get(data[0].get("Article (Author et al YYYY)") if data else paper, {})
            doi = ov.get("DOI", "")
            for r in data:
                name = r.get("Sample Name")
                why = []
                if row_errors.get(name):
                    why.append("QC errors " + ",".join(sorted(set(row_errors[name]))))
                if require_coords and (_f(r.get("Latitude")) is None or _f(r.get("Longitude")) is None):
                    why.append("no coordinates")
                if require_year and not str(r.get("Sampling Year") or "").strip():
                    why.append("no sampling year")
                k = _key(r, compounds)
                if not why and k is not None and k in seen:
                    why.append(f"duplicate of {seen[k]}")
                if why:
                    excluded.append({"paper": paper, "sample": name, "reason": "; ".join(why)})
                    continue
                if k is not None:
                    seen[k] = f"{paper}/{name}"
                papers_in.add(paper)
                warn = ",".join(sorted(set(row_warns.get(name, []))))
                wide.append({**r, "DOI": doi, "Country": ov.get("Country", ""), "Paper status": a["status"],
                             "QC warnings": warn})
                for p in prov:
                    if p.get("Sample Name") != name or p.get("Sample Type", "") != (r.get("Sample Type") or ""):
                        continue
                    if p.get("Grounded") == "not_found":
                        continue
                    val = p.get("Value")
                    num, cens, limit, ctype = _f(val), False, None, ""
                    m = _CENS.match(str(val))
                    if m:   # "<x" below a limit (left), ">x" above the calibration range (right)
                        cens, limit, num = True, _f(m.group(2)), None
                        ctype = "right" if m.group(1) in (">", "≥") else "left"
                    elif num is None:
                        cens, ctype = True, "left"   # ND with no limit printed
                    long_rows.append({
                        "doi": doi, "article": r.get("Article (Author et al YYYY)"), "country": ov.get("Country", ""),
                        "sample_name": name, "sample_type": r.get("Sample Type"),
                        "latitude": r.get("Latitude"), "longitude": r.get("Longitude"),
                        "sampling_year": r.get("Sampling Year"), "sampling_month": r.get("Sampling Month"),
                        "sample_date": r.get("Sample Date (MM/DD/YYY)"), "analysis_method": r.get("Analysis Method"),
                        "compound": p.get("Compound"), "value": num, "censored": cens, "censor_limit": limit,
                        "censor_type": ctype,
                        "value_text": val, "unit": r.get("Units"), "source": p.get("Source"),
                        "grounded": p.get("Grounded") or "", "paper_status": a["status"], "qc_warnings": warn,
                    })

    wide_cols = list(schema.columns) + ["DOI", "Country", "Paper status", "QC warnings"]
    _write(dest / "GLOBAL_PFAS_wide.csv", wide, wide_cols)
    long_cols = ["doi", "article", "country", "sample_name", "sample_type", "latitude", "longitude",
                 "sampling_year", "sampling_month", "sample_date", "analysis_method", "compound", "value",
                 "censored", "censor_limit", "censor_type", "value_text", "unit", "source", "grounded", "paper_status", "qc_warnings"]
    _write(dest / "GLOBAL_PFAS_long.csv", long_rows, long_cols)
    _write(dest / "excluded_rows.csv", excluded, ["paper", "sample", "reason"])

    lats = [_f(r["Latitude"]) for r in wide]
    lons = [_f(r["Longitude"]) for r in wide]
    years = [int(float(r["Sampling Year"])) for r in wide if _f(r.get("Sampling Year")) is not None]
    card = {
        "papers_seen": sum(papers_status.values()),
        "papers_by_status": dict(papers_status),
        "papers_contributing": len(papers_in),
        "samples": len(wide),
        "measurements": len(long_rows),
        "detected_measurements": sum(1 for r in long_rows if not r["censored"]),
        "censored_measurements": sum(1 for r in long_rows if r["censored"]),
        "excluded_rows": len(excluded),
        "excluded_by_reason": dict(Counter(e["reason"].split(":")[0].split(";")[0] for e in excluded).most_common()),
        "by_sample_type": dict(Counter(r.get("Sample Type") for r in wide).most_common()),
        "by_country": dict(Counter(r.get("Country") or "unknown" for r in wide).most_common()),
        "by_compound": dict(Counter(r["compound"] for r in long_rows).most_common()),
        "year_range": [min(years), max(years)] if years else None,
        "bbox": [min(lats), min(lons), max(lats), max(lons)] if lats else None,
        "rules": {"paper_statuses": list(statuses), "require_coords": require_coords,
                  "require_year": require_year, "values": "grounded in paper text or censored text",
                  "duplicates": "same rounded coords + year + sample type + identical values, kept once"},
    }
    (dest / "dataset_card.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    return card


def _write(path: Path, rows: list[dict], cols: list[str]):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})
